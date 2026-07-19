import os
from getpass import getuser
from pathlib import Path
from typing import Any, List, Optional, Tuple, Type, Union

import yaml
from pydantic import field_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource
from pydantic_settings.sources import InitSettingsSource

# from pydantic_settings.sources import YamlConfigSettingsSource

default_yaml_path = os.path.join(os.environ["MY_HOME"], "config")
YAML_PATH = os.environ.get("YAML_CONFIG_PATH", default_yaml_path)


PathType = Union[Path, str, List[Union[Path, str]], Tuple[Union[Path, str], ...]]
DEFAULT_PATH: PathType = Path("")


class YamlConfigSettingsSource(InitSettingsSource):
    """
    A source class that loads variables from a yaml file
    """

    def __init__(
        self,
        settings_cls: Type[BaseSettings],
        yaml_file: Optional[PathType] = None,
        yaml_file_encoding: Optional[str] = None,
    ):
        yaml_file = DEFAULT_PATH if yaml_file is None else yaml_file

        self.yaml_file_path = yaml_file if yaml_file != DEFAULT_PATH else settings_cls.model_config.get("yaml_file")
        self.yaml_file_encoding = (
            yaml_file_encoding
            if yaml_file_encoding is not None
            else settings_cls.model_config.get("yaml_file_encoding")
        )
        self.yaml_data = self._read_files(self.yaml_file_path)
        super().__init__(settings_cls, self.yaml_data)

    def _read_file(self, file_path: Path) -> dict[str, Any]:
        with open(file_path, encoding=self.yaml_file_encoding) as yaml_file:
            return yaml.safe_load(yaml_file)

    def _read_files(self, files: Optional[PathType]) -> dict[str, Any]:
        if files is None:
            return {}
        if isinstance(files, (str, os.PathLike)):
            files = [files]
        _vars: dict[str, Any] = {}
        for file in files:
            file_path = Path(file).expanduser()
            if file_path.is_file():
                _vars.update(self._read_file(file_path))
        return _vars


class YamlSettings(BaseSettings):
    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: Type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            YamlConfigSettingsSource(settings_cls),
            env_settings,
            file_secret_settings,
            dotenv_settings,
        )

    @field_validator("path", "default_path", check_fields=False)
    @classmethod
    def path_validator(cls, path):
        # check_fields parameter: https://docs.pydantic.dev/latest/concepts/validators/#field-checks
        # Add here other placeholder replacement if you add more placeholder in the "path" variable

        return path.replace(":USER", getuser())
