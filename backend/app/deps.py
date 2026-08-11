from functools import lru_cache
from app.adaptive.planner import PracticePlanner
from app.adaptive.service import AdaptiveService
from app.adaptive.topic_selector import TopicSelector
from app.attempts.evaluator import AnswerEvaluator
from app.attempts.repository import AttemptRepository
from app.attempts.service import AttemptService
from app.config import get_settings
from app.embeddings.ollama import OllamaEmbeddingProvider
from app.exams.mock import MockExamService
from app.exams.planner import ExamPlanner
from app.exams.service import ExamService
from app.learners.analyzer import PerformanceAnalyzer
from app.learners.repository import LearnerRepository
from app.learners.service import LearnerService
from app.llm.ollama import OllamaLLMProvider
from app.preparations.repository import PreparationRepository
from app.preparations.service import PreparationService
from app.questions.generator import QuestionGenerator
from app.questions.repository import QuestionRepository
from app.questions.service import QuestionService
from app.questions.validator import QuestionValidator
from app.rag.chunker import Chunker
from app.rag.loader import DocumentLoader
from app.rag.prompt_builder import PromptBuilder
from app.rag.service import RAGService
from app.retrieval.dense import DenseRetriever
from app.retrieval.fusion import ResultFusion
from app.retrieval.reranker import Reranker
from app.retrieval.service import RetrievalService
from app.retrieval.sparse import SparseRetriever
from app.sessions.policy import SessionPolicy
from app.sessions.service import SessionService
from app.tutor.graph import TutorGraph
from app.vector_store.faiss import FAISSVectorStore


@lru_cache
def get_retrieval_service() -> RetrievalService:
    """Dependency provider for singleton RetrievalService instance."""
    settings = get_settings()
    embeddings = OllamaEmbeddingProvider(
        base_url=settings.ollama_base_url,
        model=settings.embedding_model,
    )
    vector_store = FAISSVectorStore(
        storage_path=settings.vector_store_path,
    )
    sparse_retriever = SparseRetriever(
        storage_path=settings.vector_store_path,
    )
    dense_retriever = DenseRetriever(
        vector_store=vector_store,
        embeddings=embeddings,
    )
    fusion = ResultFusion(
        rrf_k=settings.rrf_k,
    )
    reranker = Reranker()

    return RetrievalService(
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
        fusion=fusion,
        reranker=reranker,
        dense_top_k=settings.dense_top_k,
        sparse_top_k=settings.sparse_top_k,
        rerank_top_k=settings.rerank_top_k,
    )


@lru_cache
def get_rag_service() -> RAGService:
    """Dependency provider for singleton RAGService instance."""
    settings = get_settings()
    loader = DocumentLoader()
    chunker = Chunker(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    embeddings = OllamaEmbeddingProvider(
        base_url=settings.ollama_base_url,
        model=settings.embedding_model,
    )
    vector_store = FAISSVectorStore(
        storage_path=settings.vector_store_path,
    )
    sparse_retriever = SparseRetriever(
        storage_path=settings.vector_store_path,
    )
    retrieval_service = get_retrieval_service()
    llm = OllamaLLMProvider(
        base_url=settings.ollama_base_url,
        model=settings.llm_model,
    )
    prompt_builder = PromptBuilder()

    return RAGService(
        loader=loader,
        chunker=chunker,
        embeddings=embeddings,
        vector_store=vector_store,
        sparse_retriever=sparse_retriever,
        retrieval_service=retrieval_service,
        llm=llm,
        prompt_builder=prompt_builder,
        top_k=settings.retrieval_top_k,
    )


@lru_cache
def get_question_repository() -> QuestionRepository:
    """Dependency provider for singleton QuestionRepository instance."""
    settings = get_settings()
    return QuestionRepository(storage_path=settings.vector_store_path)


@lru_cache
def get_question_service() -> QuestionService:
    """Dependency provider for singleton QuestionService instance."""
    settings = get_settings()
    retrieval_service = get_retrieval_service()
    llm = OllamaLLMProvider(
        base_url=settings.ollama_base_url,
        model=settings.llm_model,
    )
    generator = QuestionGenerator(llm=llm)
    validator = QuestionValidator()
    repository = get_question_repository()

    return QuestionService(
        retrieval_service=retrieval_service,
        generator=generator,
        validator=validator,
        repository=repository,
    )


@lru_cache
def get_attempt_repository() -> AttemptRepository:
    """Dependency provider for singleton AttemptRepository instance."""
    settings = get_settings()
    return AttemptRepository(storage_path=settings.vector_store_path)


@lru_cache
def get_performance_analyzer() -> PerformanceAnalyzer:
    """Dependency provider for singleton PerformanceAnalyzer instance."""
    settings = get_settings()
    return PerformanceAnalyzer(
        recent_window=settings.recent_attempt_window,
        recent_weight=settings.mastery_recent_weight,
        overall_weight=settings.mastery_overall_weight,
    )


@lru_cache
def get_learner_repository() -> LearnerRepository:
    """Dependency provider for singleton LearnerRepository instance."""
    settings = get_settings()
    return LearnerRepository(storage_path=settings.vector_store_path)


@lru_cache
def get_learner_service() -> LearnerService:
    """Dependency provider for singleton LearnerService instance."""
    attempt_repository = get_attempt_repository()
    learner_repository = get_learner_repository()
    analyzer = get_performance_analyzer()
    question_repository = get_question_repository()

    return LearnerService(
        attempt_repository=attempt_repository,
        learner_repository=learner_repository,
        analyzer=analyzer,
        question_repository=question_repository,
    )


@lru_cache
def get_attempt_service() -> AttemptService:
    """Dependency provider for singleton AttemptService instance."""
    settings = get_settings()
    question_repository = get_question_repository()
    llm = OllamaLLMProvider(
        base_url=settings.ollama_base_url,
        model=settings.llm_model,
    )
    evaluator = AnswerEvaluator(
        llm=llm,
        numerical_tolerance=settings.numerical_tolerance,
    )
    attempt_repository = get_attempt_repository()
    learner_service = get_learner_service()

    return AttemptService(
        question_repository=question_repository,
        evaluator=evaluator,
        attempt_repository=attempt_repository,
        learner_service=learner_service,
    )


@lru_cache
def get_topic_selector() -> TopicSelector:
    """Dependency provider for singleton TopicSelector instance."""
    settings = get_settings()
    return TopicSelector(
        priority_mastery_weight=settings.priority_mastery_weight,
        priority_recent_weight=settings.priority_recent_weight,
        priority_error_weight=settings.priority_error_weight,
    )


@lru_cache
def get_practice_planner() -> PracticePlanner:
    """Dependency provider for singleton PracticePlanner instance."""
    settings = get_settings()
    return PracticePlanner(
        easy_threshold=settings.mastery_easy_threshold,
        medium_threshold=settings.mastery_medium_threshold,
        recent_threshold=settings.recent_accuracy_difficulty_threshold,
        max_count=settings.adaptive_max_count,
    )


@lru_cache
def get_adaptive_service() -> AdaptiveService:
    """Dependency provider for singleton AdaptiveService instance."""
    learner_service = get_learner_service()
    topic_selector = get_topic_selector()
    planner = get_practice_planner()
    question_service = get_question_service()

    return AdaptiveService(
        learner_service=learner_service,
        topic_selector=topic_selector,
        planner=planner,
        question_service=question_service,
    )


@lru_cache
def get_session_policy() -> SessionPolicy:
    """Dependency provider for singleton SessionPolicy instance."""
    return SessionPolicy()


@lru_cache
def get_session_service() -> SessionService:
    """Dependency provider for singleton SessionService instance."""
    adaptive_service = get_adaptive_service()
    attempt_service = get_attempt_service()
    rag_service = get_rag_service()
    policy = get_session_policy()
    question_service = get_question_service()

    return SessionService(
        adaptive_service=adaptive_service,
        attempt_service=attempt_service,
        rag_service=rag_service,
        policy=policy,
        question_service=question_service,
    )


@lru_cache
def get_exam_service() -> ExamService:
    """Dependency provider for singleton ExamService instance."""
    settings = get_settings()
    return ExamService(profile_dir=settings.exam_profile_dir)


@lru_cache
def get_preparation_repository() -> PreparationRepository:
    """Dependency provider for singleton PreparationRepository instance."""
    settings = get_settings()
    return PreparationRepository(storage_path=settings.vector_store_path)


@lru_cache
def get_preparation_service() -> PreparationService:
    """Dependency provider for singleton PreparationService instance."""
    repo = get_preparation_repository()
    exam_service = get_exam_service()
    return PreparationService(repository=repo, exam_service=exam_service)


@lru_cache
def get_exam_planner() -> ExamPlanner:
    """Dependency provider for singleton ExamPlanner instance."""
    settings = get_settings()
    exam_service = get_exam_service()
    learner_service = get_learner_service()
    return ExamPlanner(
        exam_service=exam_service,
        learner_service=learner_service,
        weakness_weight=settings.exam_weakness_weight,
        importance_weight=settings.exam_importance_weight,
    )


@lru_cache
def get_mock_exam_service() -> MockExamService:
    """Dependency provider for singleton MockExamService instance."""
    exam_service = get_exam_service()
    planner = get_exam_planner()
    question_service = get_question_service()
    attempt_service = get_attempt_service()
    return MockExamService(
        exam_service=exam_service,
        planner=planner,
        question_service=question_service,
        attempt_service=attempt_service,
    )


@lru_cache
def get_tutor_graph() -> TutorGraph:
    """Dependency provider for singleton TutorGraph LangGraph orchestrator."""
    settings = get_settings()
    llm = OllamaLLMProvider(
        base_url=settings.ollama_base_url,
        model=settings.llm_model,
    )
    rag_service = get_rag_service()
    question_service = get_question_service()
    attempt_service = get_attempt_service()
    learner_service = get_learner_service()
    adaptive_service = get_adaptive_service()
    session_service = get_session_service()
    exam_planner = get_exam_planner()
    prep_service = get_preparation_service()

    return TutorGraph(
        llm=llm,
        rag_service=rag_service,
        question_service=question_service,
        attempt_service=attempt_service,
        learner_service=learner_service,
        adaptive_service=adaptive_service,
        session_service=session_service,
        exam_planner=exam_planner,
        preparation_service=prep_service,
    )
