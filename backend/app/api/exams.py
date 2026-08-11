import logging
from fastapi import APIRouter, Depends, HTTPException, status
from app.deps import get_exam_planner, get_exam_service, get_mock_exam_service, get_question_service
from app.exams.mock import MockExamService
from app.exams.planner import ExamPlanner
from app.exams.service import ExamService
from app.models.exam import (
    ExamPracticePlan,
    ExamPracticeRequest,
    ExamPracticeResponse,
    ExamProfile,
    ExamReadiness,
    MockExam,
    MockExamRequest,
)
from app.models.question import QuestionRequest, QuestionType
from app.questions.service import QuestionService

logger = logging.getLogger(__name__)

router = APIRouter(tags=["exams"])


@router.get("/exams", response_model=list[ExamProfile], status_code=status.HTTP_200_OK)
async def list_exams(exam_service: ExamService = Depends(get_exam_service)) -> list[ExamProfile]:
    """List all available competitive exam profiles."""
    return exam_service.list_exams()


@router.get("/exams/{exam_key}", response_model=ExamProfile, status_code=status.HTTP_200_OK)
async def get_exam(exam_key: str, exam_service: ExamService = Depends(get_exam_service)) -> ExamProfile:
    """Retrieve details of a specific competitive exam profile."""
    try:
        return exam_service.get_exam(exam_key)
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(ve))


@router.post("/exam/practice", response_model=ExamPracticeResponse, status_code=status.HTTP_200_OK)
async def create_exam_practice(
    request: ExamPracticeRequest,
    planner: ExamPlanner = Depends(get_exam_planner),
    question_service: QuestionService = Depends(get_question_service),
) -> ExamPracticeResponse:
    """Generate an exam-aware practice plan and retrieve assigned practice questions."""
    try:
        plan: ExamPracticePlan = planner.create_plan(
            user_id=request.user_id,
            exam_key=request.exam_key,
            count=request.count,
        )
        q_req_kwargs = {
            "topic": plan.topic_key,
            "difficulty": plan.difficulty,
            "count": plan.question_count,
        }
        if plan.question_type:
            q_req_kwargs["question_type"] = plan.question_type

        q_resp = question_service.get_existing(QuestionRequest(**q_req_kwargs))
        return ExamPracticeResponse(plan=plan, questions=q_resp.questions)
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    except Exception as e:
        logger.error(f"Error generating exam practice: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate exam practice: {str(e)}",
        )


@router.post("/exam/mock", response_model=MockExam, status_code=status.HTTP_200_OK)
async def create_mock_exam(
    request: MockExamRequest,
    mock_service: MockExamService = Depends(get_mock_exam_service),
) -> MockExam:
    """Generate a mock exam session adhering to exam topic distribution."""
    try:
        mock = mock_service.create_mock(user_id=request.user_id, exam_key=request.exam_key)
        return mock
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    except Exception as e:
        logger.error(f"Error creating mock exam: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create mock exam: {str(e)}",
        )


@router.get("/exam/readiness/{user_id}/{exam_key}", response_model=ExamReadiness, status_code=status.HTTP_200_OK)
async def get_exam_readiness(
    user_id: str,
    exam_key: str,
    planner: ExamPlanner = Depends(get_exam_planner),
) -> ExamReadiness:
    """Calculate deterministic student exam readiness and weighted syllabus coverage."""
    try:
        readiness = planner.calculate_readiness(user_id=user_id, exam_key=exam_key)
        return readiness
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(ve))
    except Exception as e:
        logger.error(f"Error calculating exam readiness: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to calculate exam readiness: {str(e)}",
        )
