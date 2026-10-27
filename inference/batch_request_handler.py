from typing import cast, Literal
from collections import defaultdict
from collections.abc import Callable

import io
import json
import string
from pathlib import Path

import pandas as pd

from .clients import LLMClient
from .persona_registry import PersonaConfig

from .utils import TaskInfo, QuestionType, BatchFile, BatchInfo
from .utils import TEMP_PATH, STATIC_ID_COLUMN, QUESTION_COLUMN, GROUND_TRUTH_COLUMN
from .utils import logging

log = logging.getLogger(__name__)
log.setLevel(logging.DEBUG)


class BatchRequestHandler:
    """Helper class used to read and write JSON files with request and response data."""

    @staticmethod
    def _create_file(
        task_id: str,
        file_type: Literal["personas", "derived_personas", "answers", "judgments"]
    ) -> Path:
        request_file = TEMP_PATH / f"{task_id}/requests/{file_type}.jsonl"
        request_file.parent.mkdir(parents=True, exist_ok=True)
        return request_file

    @staticmethod
    def create_question_prompt(
        task_data: dict[str, str],
        question_type: QuestionType,
    ) -> str:
        """Returns a question prompt template with filled out placeholders.

        For a given question type, fetches the correct prompt template and fills all placeholders.

        Args:
            task_data (dict[str, str]): A dictionary containing the relevant information to fill in placeholders.
            question_type (QuestionType): String identifier of the correct question template. Must be "open_question",
                "mc_question" or "summarization".

        Returns:
            str: Returns the filled template string.
        """
        template = question_type.template

        prompt_kwargs = {"question": task_data[QUESTION_COLUMN]}
        if question_type == QuestionType.MC:
            letters = string.ascii_uppercase
            choices = "\n".join(
                f"({letters[i]}) {answer}" for i, answer in enumerate(task_data[GROUND_TRUTH_COLUMN])
            )
            prompt_kwargs["choices"] = choices

        return template.format(**prompt_kwargs)

    def create_persona_batch_request_file(
        self,
        task_config: TaskInfo,
        dataframe: pd.DataFrame,
        persona_configs: list[PersonaConfig],
        llm_client: LLMClient
    ) -> tuple[Path, int]:
        """Creates a request file for persona generation.

        Args:
            task_config (TaskConfig): Task configuration attributes.
            dataframe (pd.DataFrame): Dataframe containing samples of the task.
            persona_configs (list[PersonaConfig]): List of persona configurations.
            llm_client (LLMClient): LLM client instance.

        Returns:
            tuple[Path, int]: A string identifier of the created task request file and number of requests created.

        Raises:
            OSError: If the request file cannot be written to disk.
        """
        return self._create_persona_request_file(
            "personas", task_config, dataframe, persona_configs, llm_client)

    def create_derived_persona_batch_request_file(
        self,
        task_config: TaskInfo,
        dataframe: pd.DataFrame,
        persona_configs: list[PersonaConfig],
        llm_client: LLMClient
    ) -> tuple[Path, int]:
        """Creates a request file for derived persona generation.

        Derived personas are created by rewriting the source persona of the same sample. Samples whose source
        persona is missing are skipped.

        Args:
            task_config (TaskConfig): Task configuration attributes.
            dataframe (pd.DataFrame): Dataframe containing samples of the task.
            persona_configs (list[PersonaConfig]): List of derived persona configurations.
            llm_client (LLMClient): LLM client instance.

        Returns:
            tuple[Path, int]: A string identifier of the created task request file and number of requests created.

        Raises:
            OSError: If the request file cannot be written to disk.
        """
        return self._create_persona_request_file(
            "derived_personas", task_config, dataframe, persona_configs, llm_client)

    def _create_persona_request_file(
        self,
        file_type: Literal["personas", "derived_personas"],
        task_config: TaskInfo,
        dataframe: pd.DataFrame,
        persona_configs: list[PersonaConfig],
        llm_client: LLMClient
    ) -> tuple[Path, int]:
        request_count = 0
        request_file = self._create_file(task_config.task_id, file_type)
        with request_file.open("w", encoding="utf-8") as f:
            for row_dict in dataframe.to_dict(orient="records"):
                for persona_config in persona_configs:
                    template = persona_config.template
                    persona_name = persona_config.name

                    if persona_name in row_dict and row_dict[persona_name] is not None:
                        continue

                    prompt_kwargs = {
                        "task_type": task_config.field,
                        "question": row_dict[QUESTION_COLUMN]}
                    if persona_config.source is not None:
                        source_persona = row_dict.get(persona_config.source)
                        if source_persona is None or pd.isna(source_persona):
                            continue
                        prompt_kwargs["persona"] = source_persona

                    prompt = template.format(**prompt_kwargs)

                    custom_id = f"{row_dict[STATIC_ID_COLUMN]}_{persona_name}"
                    llm_client.write_prompt(f, custom_id, prompt)
                    request_count += 1
        return request_file, request_count

    def create_answer_batch_request_file(
        self,
        task_config: TaskInfo,
        dataframe: pd.DataFrame,
        question_type: QuestionType,
        persona_configs: list[PersonaConfig],
        llm_client: LLMClient
    ) -> tuple[Path, int]:
        """Creates a request file for task question answering.

        Args:
            task_config (TaskConfig): Task configuration attributes.
            dataframe (pd.DataFrame): Dataframe containing samples of the task.
            question_type (str): The question type of this task.
            persona_configs (list[PersonaConfig]): List of persona configurations.
            llm_client (LLMClient): LLM client instance.

        Returns:
            tuple[Path, int]: A string identifier of the created task request file and number of requests created.

        Raises:
            OSError: If the request file cannot be written to disk.
        """
        request_count = 0
        request_file = self._create_file(task_config.task_id, "answers")
        with request_file.open("w", encoding="utf-8") as f:
            for row_dict in dataframe.to_dict(orient="records"):
                row_dict = cast(dict[str, str], row_dict)
                prompt = self.create_question_prompt(
                    row_dict, question_type)

                for persona_config in persona_configs:
                    persona_name = persona_config.name
                    answer_column_df = persona_config.answer_column

                    if answer_column_df in row_dict and row_dict[answer_column_df] is not None:
                        continue

                    custom_id = f"{row_dict[STATIC_ID_COLUMN]}_{answer_column_df}"
                    llm_client.write_prompt(f, custom_id, prompt, row_dict[persona_name])
                    request_count += 1
        return request_file, request_count

    @staticmethod
    def _fill_judgment_prompt(
        sample_id: str,
        sample_data: dict[str, str],
        answer_column: str,
        reference_column: str,
        question_type: QuestionType
    ) -> str:
        """Fills the judgment prompt.

        To mitigate any biases towards an answer, the answers are shuffled. If the sample id is odd, the reference
        answer is put first, else it is second.

        Args:
            sample_id (str): String identifier of the sample.
            sample_data (dict[str, str]): Dictionary containing the sample data.
            answer_column (str): Key of the answer to compare.
            reference_column (str): Key of the reference answer.
            question_type (QuestionType): The type of questions of the task samples. Selects the judge template.

        Returns:
            str: Filled template.
        """
        prompt_template = question_type.judge_template
        sample_number = int(sample_id.split("_")[-1])
        translations = [sample_data[reference_column], sample_data[answer_column]]
        if sample_number % 2 == 0:
            translations.reverse()

        prompt = prompt_template.format(
            reference=sample_data[QUESTION_COLUMN],
            translation_1=translations[0],
            translation_2=translations[1])
        return prompt

    def create_judgment_batch_request_file(
        self,
        task_config: TaskInfo,
        dataframe: pd.DataFrame,
        question_type: QuestionType,
        persona_configs: list[PersonaConfig],
        reference_cfg: PersonaConfig,
        llm_client: LLMClient,
    ) -> tuple[Path, int]:
        """Creates a request file for judgment inference.

        Args:
            task_config (TaskConfig): Task configuration.
            dataframe (pd.DataFrame): Dataframe containing samples of the task.
            question_type (QuestionType): The type of questions of the task samples. Selects the judge template.
            persona_configs (list[PersonaConfig]): List of persona configurations.
            reference_cfg (PersonaConfig): The persona type used as a baseline for comparison.
            llm_client (LLMClient): LLM client instance.

        Returns:
            tuple[Path, int]: A string identifier of the created task request file and number of requests created.

        Raises:
            OSError: If the request file cannot be written to disk.
        """
        request_count = 0
        request_file = self._create_file(task_config.task_id, "judgments")
        with request_file.open("w", encoding="utf-8") as f:
            for row_dict in dataframe.to_dict(orient="records"):
                row_dict = cast(dict[str, str], row_dict)
                for cfg in persona_configs:
                    judgment_column = cfg.judgment_column
                    if (
                        cfg.name == reference_cfg.name or
                        judgment_column in row_dict and row_dict[judgment_column] is not None or
                        cfg.answer_column not in row_dict or
                        cfg.answer_column in row_dict and row_dict[cfg.answer_column] is None
                    ):
                        continue

                    static_id = row_dict[STATIC_ID_COLUMN]
                    prompt = self._fill_judgment_prompt(
                        static_id, row_dict, cfg.answer_column, reference_cfg.answer_column, question_type)

                    custom_id = f"{static_id}_{judgment_column}"
                    llm_client.write_prompt(f, custom_id, prompt)
                    request_count += 1
        return request_file, request_count

    @staticmethod
    def read_response_stream(
        batch_info: BatchInfo,
        batch_file: BatchFile,
        write_fn: Callable[[BatchInfo, io.TextIOBase], None],
    ) -> None:
        """Retrieve an API batch response and save it to a local file.

        Args:
            batch_info (BatchInfo): Metadata required to retrieve the batch results.
            batch_file (BatchFile): Local/remote file information for the batch output.
            write_fn (Callable[[BatchInfo, io.TextIOBase], None]): Callable that writes
                the batch response to the given file object in JSONL format.
        """
        local_file_path = batch_file.local_file_path
        if local_file_path.exists() and local_file_path.stat().st_size > 0:
            log.debug("File already fetched.")
            return

        with local_file_path.open("w", encoding="utf-8") as f:
            write_fn(batch_info, f)

    @staticmethod
    def read_response_file(file_name: Path, read_line_fn: Callable[[str], tuple[str, str]]) -> pd.DataFrame:
        """Helper function that reads the contents of a batch response JSON file.

        The contents are returned as a pandas dataframe.

        Args:
            file_name (Path): Path to the JSON file to read.
            read_line_fn (Callable[[str], tuple[str, str]]): Callable that reads a line of JSONL.

        Returns:
            pd.DataFrame: Dataframe containing one row per sample and one column for each persona type.
        """
        log.info("Reading response file %s", file_name)
        response_data = defaultdict(lambda: defaultdict(None))

        with file_name.open("r", encoding="utf-8") as f:
            for line in f:
                key, completion = read_line_fn(line)

                # The custom id is constructed from the manually defined static_id and the persona type
                response_id = key.split("_")
                sample_id = "_".join(response_id[:2])
                column_id = "_".join(response_id[2:])

                if completion == "":
                    completion = None
                response_data[sample_id][column_id] = completion

        structured_response = [
            {STATIC_ID_COLUMN: static_id, **responses}
            for static_id, responses in response_data.items()
        ]

        return pd.DataFrame(structured_response)

    @staticmethod
    def read_error_file(file_name: Path) -> list[str]:
        """Reads the contents of an error file and returns a list with each unique error message.

        Args:
            file_name (Path): File path to the error file.

        Returns:
            list[str]: A list of error messages
        """

        error_messages = set()
        with file_name.open("r", encoding="utf-8") as f:
            for line in f:
                response_line = json.loads(line)
                try:
                    response = response_line["response"]["body"]["error"]["message"]
                    error_messages.add(response)
                except (KeyError, TypeError) as e:
                    log.error("Error while reading file: %s", e, exc_info=True)

        return list(error_messages)
