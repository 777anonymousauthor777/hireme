from typing import List

from pydantic import BaseModel, Field, field_validator, model_validator

from core.utils.logger import get_logger

logger = get_logger("hireme")


class MismatchError(Exception):
    def __init__(self, msg):
        self.msg = msg

    def __str__(self):
        return self.msg


def override_evaluation(response: dict, reasoning_0: str = "Requirement not detected") -> dict:
    """
    Manually replace the evaluations provided by the LLM to guarantee alignment in terms of score - references.
    """

    if (response["evaluation"] == 0) and ((len(response["references"]) > 0) | (response["reasoning"] != reasoning_0)):
        response["references"] = []
        response["reasoning"] = reasoning_0
        logger.warning("References and reasoning overridden to [] and default sentence.")

    if (response["evaluation"] > 0) and ((len(response["references"]) == 0) | (response["reasoning"] == reasoning_0)):
        response["evaluation"] = 0
        logger.warning("Evaluation score overridden to 0")

    return response


class RequiredCompetence(BaseModel):
    name: str = Field(..., description="Name of the competence in the job position. For example, 'Python'.")
    evaluation: int = Field(
        ...,
        ge=0,
        le=2,
        description="Evaluation on a scale from 0 to 2 indicating how well the candidate meets the competence. "
        "The evaluation output must consist in an integer number only. "
        "The score is assigned to the following criteria: "
        "- you must assign score 0 if the competence is neither explicitly mentioned in the candidate's CV nor "
        "deducible from his/her background; "
        "- you must assign score 1 if the competence is not explicitly mentioned in the CV but it is inferable from the"
        " candidate's resume (formation, past experiences etc.); "
        "- you must assign score 2 if the competence is explicitly mentioned in the CV "
        "(for example, the competence is listed as skill or applied during past experiences). ",
    )
    reasoning: str = Field(
        ...,
        description="Explanatory comment on the candidate's skill assessment compared to the required one. "
        "If score assigned is 0, return the following sentence ```Requirement not detected```",
    )
    references: List[str] = Field(
        ...,
        description="List of !!!EVERY!!! sentence and/or keyword used to assign the evaluation score from 0 to 2. "
        "CRITICAL: you must be report the exact same sentences/words found in the resume. "
        "Return empty list [] if the evaluation score you returned is 0.",
    )

    @field_validator("evaluation")  # noqa
    @classmethod
    def validate_competence(cls, value):
        if str(value) not in ["0", "1", "2"]:
            raise ValueError("evaluation must be in list ['0', '1', '2']")
        return int(value)

    @model_validator(mode="after")
    def check_score_and_references(self) -> "RequiredCompetence":
        if (self.evaluation != 0) and (len(self.references) == 0):
            raise MismatchError("If evaluation != 0, references must not be empty.")
        if (self.evaluation == 0) and (len(self.references) != 0):
            raise MismatchError("If evaluation == 0, references must be empty.")
        return self


class RequiredResponsibility(BaseModel):
    name: str = Field(..., description="Responsibility specified in the job position.")
    evaluation: int = Field(
        ...,
        ge=0,
        le=2,
        description="Evaluation on a scale from 0 to 2 indicating how well the candidate meets the responsibility. "
        "Specifically: "
        "- 0 will be assigned to responsibilities that are in no way present or deducible from the CV; "
        "- 1 will be assigned to responsibilities for which the candidate has work experience in a "
        "role from which a related responsibility can reasonably be inferred; "
        "- 2 will be assigned to responsibilities for which the candidate has work experience in a role "
        "that undoubtedly included that responsibility",
    )
    reasoning: str = Field(
        ...,
        description="Explanatory comment on the evaluation of the candidate's responsibility compared to the required "
        "one. If score assigned is 0, return the following sentence ```Requirement not detected```",
    )
    references: List[str] = Field(
        ...,
        description="List of !!!EVERY!!! sentence and/or keyword used to assign the evaluation score from 0 to 2. "
        "CRITICAL: you must be report the exact same sentences/words found in the resume. "
        "Return empty list [] if the evaluation score you returned is 0.",
    )


class RequiredExperience(BaseModel):
    name: str = Field(..., description="Experience required in the job position.")
    minimum_required_years_experience: float = Field(
        ...,
        ge=0,
        description="Minimum required years of experience (with one decimal). "
        "E.g.: if 5-7 years are required, you must assign 5; "
        "if at least 3 years are required, you assign 3; "
        "if no minimum is stated, you assign 0.",
    )
    maximum_required_years_experience: float = Field(
        ...,
        ge=0,
        le=100,
        description="Maximum required years of experience (with one decimal). "
        "E.g.: if 5-7 years are required, you must assign 7. "
        "If no maximum limit is stated, you assign 100. "
        "E.g.: if at least 5 years are required, you assign 100.",
    )
    evaluation: float = Field(
        ...,
        ge=0,
        description="Evaluation on a scale from 0 to 2 indicating how well the candidate meets the experience "
        "required. Specifically: "
        "- 0 will be assigned to experiences that are in no way present or deducible from the CV; "
        "- 1 will be assigned to experiences for which the candidate has work experience in related roles; "
        "- 2 will be assigned to experiences for which the candidate has work experience in that role. ",
    )
    reasoning: str = Field(
        ...,
        description="Explanatory comment on the candidate's experience compared to the required one. "
        "If score assigned is 0, return the following sentence ```Requirement not detected```",
    )
    references: List[str] = Field(
        ...,
        description="List of !!!EVERY!!! sentence and/or keyword used to assign the evaluation score from 0 to 2. "
        "CRITICAL: you must be report the exact same sentences/words found in the resume. "
        "Return empty list [] if the evaluation score you returned is 0.",
    )


class RequiredEducation(BaseModel):
    name: str = Field(..., description="Education required as stated in the job position.")
    evaluation: int = Field(
        ...,
        ge=0,
        le=2,
        description="Evaluation on a scale from 0 to 2 of the alignment of the candidate's education with the required "
        "education.",
    )
    reasoning: str = Field(
        ...,
        description="Explanatory comment on the evaluation of the candidate's education. "
        "If score assigned is 0, return the following sentence ```Requirement not detected```",
    )
    references: List[str] = Field(
        ...,
        description="List of !!!EVERY!!! sentence and/or keyword used to assign the evaluation score from 0 to 2. "
        "CRITICAL: you must be report the exact same sentences/words found in the resume. "
        "Return empty list [] if the evaluation score you returned is 0.",
    )


class Matching(BaseModel):
    required_competencies: List[RequiredCompetence] = Field(
        ...,
        description="List of required competencies and their evaluation.",
    )
    required_responsibilities: List[RequiredResponsibility] = Field(
        ...,
        description="List of required responsibilities and their evaluation.",
    )
    required_experiences: List[RequiredExperience] = Field(
        ...,
        description="List of required experiences in the job position.",
    )
    required_education: RequiredEducation = Field(..., description="Education required in the job position.")
