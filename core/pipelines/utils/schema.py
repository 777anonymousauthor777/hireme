from core.utils.logger import get_logger

logger = get_logger("hireme")


def extract_schema(requirement_type: str, llm_name: str):
    schema_map = {
        "required_competencies": "RequiredCompetence",
        "required_responsibilities": "RequiredResponsibility",
        "required_experiences": "RequiredExperience",
    }

    llm_map = {
        "GPT": "core.pipelines.matching.schema",
        "LLAMA": "core.pipelines.matching.schema",
        "MIXTRAL": "core.pipelines.matching.schema",
        "QWEN": "core.pipelines.matching.schema",
        "GEMMA": "core.pipelines.matching.schema",
    }

    if requirement_type not in schema_map:
        raise NameError(f"Expected {list(schema_map.keys())}")

    if llm_name not in llm_map:
        raise NameError(f"Expected {list(llm_map.keys())}")

    module_name = llm_map[llm_name]
    schema_class = schema_map[requirement_type]

    module = __import__(module_name, fromlist=[schema_class])
    return getattr(module, schema_class)
