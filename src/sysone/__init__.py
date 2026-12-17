"""SysOne: Open-source System-One decision head with surgical LLM head replacement and distillation."""

from sysone.calibrate import CalibrationReport, TemperatureCalibrator
from sysone.config import JevHeadConfig
from sysone.distill import (
    DecisionExample,
    DistillationConfig,
    DistillationReport,
    JevDistillationTrainer,
    TeacherLabelingReport,
    TeacherSoftTarget,
    generate_teacher_targets,
    load_teacher_targets_jsonl,
    save_teacher_targets_jsonl,
)
from sysone.eval import ModelEvalReport, evaluate_decision_model, verify_surgical_equivalence
from sysone.head import JevDecisionHead, JevDecisionOutput
from sysone.modeling import Qwen4ForDecision, QwenJevForDecision
from sysone.ollama_teacher import OllamaJevTeacher
from sysone.primitives import (
    ChoiceQuestion,
    ChoiceResult,
    MultiDecisionResult,
    NoulQuestion,
    NoulResult,
    ScoreQuestion,
    ScoreResult,
    parse_question,
    parse_questions_payload,
)
from sysone.reporting import StageReportWriter
from sysone.surgery import (
    SurgeryReport,
    extract_probe_vector_from_lm_head,
    extract_text_backbone,
    filter_qwen_state_dict,
    load_jev_head,
    save_jev_head,
)

# Primary SysOne aliases (with backward-compatible aliases retained)
SysOneDecisionHead = JevDecisionHead
SysOneDecisionOutput = JevDecisionOutput
SysOneHeadConfig = JevHeadConfig
SysOneForDecision = QwenJevForDecision
SysOneDistillationTrainer = JevDistillationTrainer
OllamaSysOneTeacher = OllamaJevTeacher

__version__ = "0.1.0"

__all__ = [
    "CalibrationReport",
    "ChoiceQuestion",
    "ChoiceResult",
    "DecisionExample",
    "DistillationConfig",
    "DistillationReport",
    "JevDecisionHead",
    "JevDecisionOutput",
    "JevDistillationTrainer",
    "JevHeadConfig",
    "ModelEvalReport",
    "MultiDecisionResult",
    "NoulQuestion",
    "NoulResult",
    "OllamaJevTeacher",
    "OllamaSysOneTeacher",
    "Qwen4ForDecision",
    "QwenJevForDecision",
    "ScoreQuestion",
    "ScoreResult",
    "StageReportWriter",
    "SurgeryReport",
    "SysOneDecisionHead",
    "SysOneDecisionOutput",
    "SysOneDistillationTrainer",
    "SysOneForDecision",
    "SysOneHeadConfig",
    "TeacherLabelingReport",
    "TeacherSoftTarget",
    "TemperatureCalibrator",
    "evaluate_decision_model",
    "extract_probe_vector_from_lm_head",
    "extract_text_backbone",
    "filter_qwen_state_dict",
    "generate_teacher_targets",
    "load_jev_head",
    "load_teacher_targets_jsonl",
    "parse_question",
    "parse_questions_payload",
    "save_jev_head",
    "save_teacher_targets_jsonl",
    "verify_surgical_equivalence",
]
