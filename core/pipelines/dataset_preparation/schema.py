from typing import List
from pydantic import BaseModel, Field


class RequiredCompetence(BaseModel):
    name: str = Field(
        ...,
        description="""
            Name of the competence in the job position.
            Rules:
            
            # RULE 1 #
            You must avoid ambiguous or overly broad terms.
            For example, instead of writing 'Python', specify 'Knowledge of the programming language Python'.
            You must use neutral phrases: avoid of using using terms such as 'excellent', 'strong', 'advanced', 'high'
            to clarify the level requested, since we are only interested in the competence itself and not in its level.
            Examples:
                - instead of saying: 'strong problem-solving ability' just say 'problem-solving ability'
                - instead of saying: 'good knowledge of Suite Office' just say 'knowledge of Suite Office'
                
            # RULE 2 #
            In case a competence requires more than one skill (for example by using 'and' condition), you must split
            the competence.
            Do not split in cases where the skills requested are only exemplification.
            Do not split in cases where there is an 'OR' condition.
            Examples to split:
                - if the competence retrieved is: 'Knowledge of SQL and NoSQL databases', then split it in:
                    <> competence 1: 'Knowledge of SQL databases'
                    <> competence 2: 'Knowledge of NoSQL databases'
                - if the competence retrieved is: 'Ability to writing legal drafts and speak in public', then split it:
                    <> competence 1: 'Ability to writing legal drafts'
                    <> competence 2: 'Ability to speak in public'
            Examples NOT to split:
                - if the competence retrieved is: 'Knowledge of programming languages such as Python, R and Matlab',
                  just keep the competence as is, without splitting.
                - if the competence retrieved is: 'Experience in Qualitative analysis or writing documents',
                  just keep the competence as is, without splitting.
                
                  
            # RULE 3 #
            Avoid using over-specific or over-bounding context that are not strictly necessary.
            Do not report preferences.
            Examples to modify:
                - competence 'Experience in designing IT solutions, possibly in the banking context' must be reported as
                  'Experience in designing IT solutions '.
                - competence 'Ability of problem-solving, possibly related to legal matters' must be reported as
                  'Ability of problem-solving'.
            Examples to keep:
                - competence 'Knowledge of accounting in the banking sector' must stay the same.
                - competence 'Knowledge of banking IT systems' must stay the same.
        """,
    )


class RequiredResponsibility(BaseModel):
    name: str = Field(..., description="Responsibility specified in the job position.")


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


class RequiredEducation(BaseModel):
    name: str = Field(..., description="Education required as stated in the job position.")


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
