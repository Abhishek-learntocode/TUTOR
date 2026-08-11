import json
import logging
import re
from langgraph.graph import StateGraph, START, END

from app.adaptive.service import AdaptiveService
from app.attempts.service import AttemptService
from app.exams.planner import ExamPlanner
from app.learners.service import LearnerService
from app.llm.base import LLMProvider
from app.models.attempt import AttemptRequest
from app.models.question import QuestionRequest, QuestionType
from app.models.rag import RAGRequest
from app.models.tutor import (
    IntentResult,
    TutorChatResponse,
    TutorIntent,
    TutorState,
)
from app.preparations.service import PreparationService
from app.questions.service import QuestionService
from app.rag.service import RAGService
from app.sessions.service import SessionService

logger = logging.getLogger(__name__)


class TutorGraph:
    """LangGraph StateGraph orchestrator for agentic tutor chat workflow with preparation-aware context."""

    def __init__(
        self,
        llm: LLMProvider,
        rag_service: RAGService,
        question_service: QuestionService,
        attempt_service: AttemptService,
        learner_service: LearnerService,
        adaptive_service: AdaptiveService,
        session_service: SessionService,
        exam_planner: ExamPlanner | None = None,
        preparation_service: PreparationService | None = None,
    ):
        self.llm = llm
        self.rag_service = rag_service
        self.question_service = question_service
        self.attempt_service = attempt_service
        self.learner_service = learner_service
        self.adaptive_service = adaptive_service
        self.session_service = session_service
        self.exam_planner = exam_planner
        self.preparation_service = preparation_service

        self.compiled_graph = self._build_graph()

    def _build_graph(self):
        """Build and compile LangGraph StateGraph."""
        builder = StateGraph(TutorState)

        # 1. Register nodes
        builder.add_node("understand", self._understand_node)
        builder.add_node("explain", self._explain_node)
        builder.add_node("practice", self._practice_node)
        builder.add_node("exam_practice", self._exam_practice_node)
        builder.add_node("question", self._question_node)
        builder.add_node("answer", self._answer_node)
        builder.add_node("performance", self._performance_node)
        builder.add_node("respond", self._respond_node)

        # 2. Add edges & conditional routing
        builder.add_edge(START, "understand")

        builder.add_conditional_edges(
            "understand",
            self._route_by_intent,
            {
                "explain": "explain",
                "practice": "practice",
                "exam_practice": "exam_practice",
                "ask_question": "question",
                "answer_question": "answer",
                "performance": "performance",
                "general": "respond",
            },
        )

        for n in ["explain", "practice", "exam_practice", "question", "answer", "performance"]:
            builder.add_edge(n, "respond")

        builder.add_edge("respond", END)

        return builder.compile()

    # --- NODE IMPLEMENTATIONS ---

    def _understand_node(self, state: TutorState) -> dict:
        """Classify user intent using LLM structured JSON output."""
        logger.info(
            f"LangGraph [understand]: user_id='{state.user_id}', prep='{state.preparation_id}', message='{state.user_message}'"
        )

        prompt = (
            "Classify the student's message into one of these intents:\n"
            "- explain: Student wants an explanation of a concept.\n"
            "- practice: Student wants general adaptive practice.\n"
            "- exam_practice: Student asks to prepare for a specific exam (e.g. GATE, JEE, UPSC).\n"
            "- ask_question: Student requests a specific question on a topic.\n"
            "- answer_question: Student is answering an existing exam question.\n"
            "- performance: Student asks about their overall progress or topic mastery.\n"
            "- general: General chat or greeting.\n\n"
            f"Student Message: '{state.user_message}'\n\n"
            "Return ONLY a JSON object matching this schema:\n"
            "{\n"
            '  "intent": "explain",\n'
            '  "topic_key": "optional topic name or null"\n'
            "}\n"
        )

        try:
            raw_response = self.llm.generate(prompt)
            match = re.search(r"\{.*\}", raw_response, re.DOTALL)
            json_str = match.group(0) if match else raw_response.strip()

            data = json.loads(json_str)
            intent_res = IntentResult.model_validate(data)
            return {"intent": intent_res.intent, "topic_key": intent_res.topic_key}
        except Exception as e:
            logger.warning(f"Failed to parse LLM intent classification: {e}. Defaulting to GENERAL.")
            return {"intent": TutorIntent.GENERAL, "topic_key": None}

    def _route_by_intent(self, state: TutorState) -> str:
        """Determine conditional route key from state.intent."""
        if not state.intent:
            return "general"
        return state.intent.value

    def _explain_node(self, state: TutorState) -> dict:
        """Delegate concept explanation to RAGService."""
        topic_target = state.topic_key or state.user_message
        rag_query = f"Explain the concept of {topic_target} based on the study material."
        try:
            rag_resp = self.rag_service.chat(RAGRequest(question=rag_query))
            exp_text = rag_resp.answer
        except Exception as e:
            logger.error(f"RAG explanation failed: {e}")
            exp_text = f"Could not retrieve grounded explanation for '{topic_target}'."

        return {
            "explanation": exp_text,
            "response": exp_text,
            "next_action": "explain",
        }

    def _practice_node(self, state: TutorState) -> dict:
        """Delegate adaptive practice generation to AdaptiveService."""
        try:
            adap_resp = self.adaptive_service.get_next_practice(user_id=state.user_id, count=1)
            q = adap_resp.questions[0] if adap_resp.questions else None
            plan = adap_resp.plan
            resp_text = (
                f"Based on your performance in '{plan.topic_key}', here is a {plan.difficulty.value} practice question:\n\n"
                f"{q.question_text if q else 'No question available.'}"
            )
            return {
                "practice_plan": plan,
                "current_question": q,
                "response": resp_text,
                "next_action": "practice",
            }
        except ValueError as ve:
            return {
                "response": f"Cannot generate adaptive practice: {str(ve)}",
                "next_action": "practice",
            }
        except Exception as e:
            logger.error(f"Adaptive practice node failed: {e}")
            return {"response": f"Failed to generate practice session: {e}", "next_action": "practice"}

    def _exam_practice_node(self, state: TutorState) -> dict:
        """Delegate exam-aware practice plan to ExamPlanner."""
        exam_key = "gate_cse"  # default fall-back exam key
        if state.preparation_id and self.preparation_service:
            try:
                prep = self.preparation_service.get(state.preparation_id)
                if prep.type == "exam" and prep.exam_key:
                    exam_key = prep.exam_key
            except Exception:
                pass

        if not self.exam_planner:
            return {
                "response": "ExamPlanner is not configured for this tutor session.",
                "next_action": "exam_practice",
            }

        try:
            plan = self.exam_planner.create_plan(user_id=state.user_id, exam_key=exam_key, count=1)
            q_resp = self.question_service.get_existing(QuestionRequest(topic=plan.topic_key, count=1))
            q = q_resp.questions[0] if q_resp.questions else None
            resp_text = (
                f"{plan.reason}\n\n"
                f"Practice Question ({plan.difficulty.value}):\n{q.question_text if q else 'No question available.'}"
            )
            return {
                "current_question": q,
                "response": resp_text,
                "next_action": "exam_practice",
            }
        except Exception as e:
            logger.error(f"Exam practice node failed: {e}")
            return {"response": f"Failed to generate exam-aware practice: {e}", "next_action": "exam_practice"}

    def _question_node(self, state: TutorState) -> dict:
        """Delegate question search/generation to QuestionService."""
        topic = state.topic_key or "study material"
        try:
            q_resp = self.question_service.get_existing(QuestionRequest(topic=topic, count=1))
            q = q_resp.questions[0] if q_resp.questions else None
            resp_text = f"Here is a question on '{topic}':\n\n{q.question_text}" if q else f"No questions found for '{topic}'."
            return {
                "current_question": q,
                "response": resp_text,
                "next_action": "ask_question",
            }
        except Exception as e:
            logger.error(f"Question node failed: {e}")
            return {"response": f"Failed to retrieve question: {e}", "next_action": "ask_question"}

    def _answer_node(self, state: TutorState) -> dict:
        """Delegate answer evaluation to AttemptService."""
        target_q_id = state.current_question.id if state.current_question else None
        if not target_q_id and state.session_id:
            try:
                sess = self.session_service.get_session(state.session_id)
                target_q_id = sess.current_question_id
            except Exception:
                pass

        if not target_q_id:
            return {
                "response": "Please specify which question you are answering or start a practice session first.",
                "next_action": "answer_question",
            }

        try:
            att_resp = self.attempt_service.submit(
                AttemptRequest(user_id=state.user_id, question_id=target_q_id, answer=state.user_message)
            )
            eval_res = att_resp.attempt.evaluation
            status_str = "Correct!" if eval_res.is_correct else "Incorrect."
            resp_text = f"{status_str} {eval_res.feedback}\nExplanation: {eval_res.explanation}"
            return {
                "last_evaluation": eval_res,
                "response": resp_text,
                "next_action": "answer_question",
            }
        except Exception as e:
            logger.error(f"Answer node failed: {e}")
            return {"response": f"Failed to evaluate answer: {e}", "next_action": "answer_question"}

    def _performance_node(self, state: TutorState) -> dict:
        """Delegate learner state summary to LearnerService."""
        try:
            states = self.learner_service.get_state(user_id=state.user_id, preparation_id=state.preparation_id)
            if not states:
                resp_text = "No topic performance history available yet for this preparation."
            else:
                lines = [f"Your topic performance for user '{state.user_id}':"]
                for s in states:
                    lines.append(
                        f"- Topic '{s.topic_key}': Mastery={s.mastery_score:.2f}, Accuracy={s.accuracy:.2f} ({s.correct_count}/{s.attempt_count})"
                    )
                resp_text = "\n".join(lines)
            return {
                "learner_states": states,
                "response": resp_text,
                "next_action": "performance",
            }
        except Exception as e:
            logger.error(f"Performance node failed: {e}")
            return {"response": f"Failed to retrieve performance profile: {e}", "next_action": "performance"}

    def _respond_node(self, state: TutorState) -> dict:
        """Formulate final conversational response if not already set."""
        if state.response:
            return {"next_action": state.next_action or "respond"}

        # General conversation fallback using local LLM
        prompt = (
            "You are a helpful competitive exam tutor.\n"
            f"User message: '{state.user_message}'\n"
            "Provide a clear, helpful response."
        )
        try:
            resp_text = self.llm.generate(prompt)
        except Exception as e:
            resp_text = f"Hello! How can I assist you with your exam prep today? ({e})"

        return {"response": resp_text, "next_action": "respond"}

    def invoke(
        self,
        user_id: str,
        message: str,
        session_id: str | None = None,
        preparation_id: str | None = None,
    ) -> TutorChatResponse:
        """Invoke compiled LangGraph workflow for incoming user chat message."""
        initial_state = TutorState(
            user_id=user_id,
            preparation_id=preparation_id,
            session_id=session_id,
            user_message=message,
        )

        final_dict = self.compiled_graph.invoke(initial_state.model_dump())

        # Extract Pydantic objects from resulting dict
        response_text = final_dict.get("response") or "Tutor graph execution completed."
        action_name = final_dict.get("next_action") or "general"
        question = final_dict.get("current_question")
        evaluation = final_dict.get("last_evaluation")

        return TutorChatResponse(
            response=response_text,
            action=action_name,
            preparation_id=preparation_id,
            session_id=session_id,
            question=question,
            evaluation=evaluation,
        )
