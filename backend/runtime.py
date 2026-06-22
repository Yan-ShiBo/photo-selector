from backend.state import SessionState, JobState, WatermarkJobState
from pic_selecter.grouper import ImageInfo
from typing import Optional
import threading

LOCK = threading.Lock()

SESSION: Optional[SessionState] = None
JOB: Optional[JobState] = None
LAST_INFOS: Optional[list[ImageInfo]] = None
WATERMARK_JOB: Optional[WatermarkJobState] = None
APP_MODE: str = "auto"
