import logging
import requests
from config import API_TIMEOUT, BACKEND_URL, LLM_API_TIMEOUT

logger = logging.getLogger(__name__)


def api_request(method: str, path: str, timeout: int = API_TIMEOUT, **kwargs):
    """Execute HTTP request against FastAPI backend service."""
    url = f"{BACKEND_URL}{path}"
    try:
        response = requests.request(method, url, timeout=timeout, **kwargs)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        logger.error(f"Backend unavailable at {BACKEND_URL}")
        raise ConnectionError(
            f"Unable to reach the backend at {BACKEND_URL}. "
            f"Please verify that the FastAPI server is running."
        )
    except requests.exceptions.HTTPError as e:
        detail = f"HTTP Error {response.status_code}"
        try:
            err_data = response.json()
            if isinstance(err_data, dict) and "detail" in err_data:
                detail = str(err_data["detail"])
        except Exception:
            pass
        logger.error(f"API HTTP Error {response.status_code} on {path}: {detail}")
        raise ValueError(detail) from e
    except requests.exceptions.Timeout:
        logger.error(f"API Timeout ({timeout}s) on {path}")
        raise TimeoutError(f"Request to backend timed out after {timeout} seconds.")
    except Exception as e:
        logger.error(f"API Request Error on {path}: {e}")
        raise e


def get_health() -> dict:
    """Fetch backend root health status."""
    return api_request("GET", "/")


def list_preparations(user_id: str) -> list[dict]:
    """Fetch all preparation contexts for a user."""
    res = api_request("GET", f"/preparations/{user_id}")
    return res.get("preparations", []) if isinstance(res, dict) else res


def create_preparation(user_id: str, name: str, preparation_type: str = "exam", exam_key: str | None = None) -> dict:
    """Create a new preparation context."""
    payload = {"user_id": user_id, "name": name, "type": preparation_type, "exam_key": exam_key}
    return api_request("POST", "/preparations", json=payload)


def get_preparation(preparation_id: str) -> dict:
    """Fetch details of a single preparation context."""
    res = api_request("GET", f"/preparations/detail/{preparation_id}")
    return res.get("preparation", {}) if isinstance(res, dict) else res


def delete_preparation(preparation_id: str) -> dict:
    """Delete a preparation context."""
    return api_request("DELETE", f"/preparations/{preparation_id}")


def list_documents() -> list[dict]:
    """Fetch list of ingested study material documents."""
    return api_request("GET", "/documents")


def upload_document(file_name: str, file_bytes: bytes) -> dict:
    """Upload a study material PDF document to backend RAG pipeline."""
    files = {"file": (file_name, file_bytes, "application/pdf")}
    return api_request("POST", "/documents/upload", files=files, timeout=LLM_API_TIMEOUT)


def send_tutor_message(
    user_id: str, message: str, session_id: str | None = None, preparation_id: str | None = None
) -> dict:
    """Send student chat message to LangGraph agentic tutor endpoint."""
    payload = {"user_id": user_id, "message": message}
    if session_id:
        payload["session_id"] = session_id
    if preparation_id:
        payload["preparation_id"] = preparation_id
    return api_request("POST", "/tutor/chat", json=payload, timeout=LLM_API_TIMEOUT)


def get_learner_state(user_id: str, preparation_id: str | None = None) -> list[dict]:
    """Fetch topic performance metrics for student."""
    res = api_request("GET", f"/learners/{user_id}")
    states = res.get("states", []) if isinstance(res, dict) else res
    if preparation_id:
        states = [s for s in states if s.get("preparation_id") == preparation_id or not s.get("preparation_id")]
    return states


def list_exams() -> list[dict]:
    """List available competitive exam profiles."""
    return api_request("GET", "/exams")


def get_exam(exam_key: str) -> dict:
    """Fetch profile details for a specific exam."""
    return api_request("GET", f"/exams/{exam_key}")


def get_exam_readiness(user_id: str, exam_key: str) -> dict:
    """Fetch student readiness score for target competitive exam."""
    return api_request("GET", f"/exam/readiness/{user_id}/{exam_key}")


def create_exam_practice(user_id: str, exam_key: str, count: int = 5) -> dict:
    """Generate exam-aware practice plan and assigned questions."""
    payload = {"user_id": user_id, "exam_key": exam_key, "count": count}
    return api_request("POST", "/exam/practice", json=payload, timeout=LLM_API_TIMEOUT)


def create_adaptive_practice(user_id: str, count: int = 5) -> dict:
    """Generate general adaptive practice plan and questions."""
    payload = {"user_id": user_id, "count": count}
    return api_request("POST", "/adaptive/practice", json=payload, timeout=LLM_API_TIMEOUT)


def create_mock_exam(user_id: str, exam_key: str) -> dict:
    """Generate a mock exam session adhering to exam topic format."""
    payload = {"user_id": user_id, "exam_key": exam_key}
    return api_request("POST", "/exam/mock", json=payload, timeout=LLM_API_TIMEOUT)


def submit_attempt(user_id: str, question_id: str, answer: str) -> dict:
    """Submit student answer to Question for evaluation and learner state update."""
    payload = {"user_id": user_id, "question_id": question_id, "answer": answer}
    return api_request("POST", "/attempts", json=payload, timeout=LLM_API_TIMEOUT)
