import asyncio
from limin import (
    Conversation,
    SystemMessage,
    UserMessage,
    AssistantMessage,
    ModelConfiguration,
    generate_completion,
    generate_completion_for_conversation,
    ToolMessage,
    check_tools
)
from limin_talk import Character, talk
from tqdm.asyncio import tqdm

from .base import (
    Dataset,
    ModelRun,
    ModelRunRow,
    PregeneratedMultiTurnDataset,
    get_conversation_from_prompts,
)


async def generate_model_run_row(
    text: str,
    system_prompt: str | None = None,
    model_configuration: ModelConfiguration | None = None,
) -> ModelRunRow:
    response = await generate_completion(
        text, system_prompt=system_prompt, model_configuration=model_configuration
    )
    conversation = get_conversation_from_prompts(
        system_prompt=system_prompt, user_prompt=text, assistant_prompt=response.content
    )
    return ModelRunRow(content=conversation)


async def generate_model_run(
    dataset: Dataset,
    system_prompt: str | None = None,
    n_parallel: int = 5,
    model_configuration: ModelConfiguration | None = None,
    show_progress: bool = True,
) -> ModelRun:
    model_run_rows = []

    progress_bar = (
        tqdm(total=len(dataset), desc="Generating model run rows")
        if show_progress
        else None
    )

    for i in range(0, len(dataset), n_parallel):
        dataset_batch = dataset.rows[i: i + n_parallel]

        tasks = [
            asyncio.create_task(
                generate_model_run_row(
                    text=text,
                    system_prompt=system_prompt,
                    model_configuration=model_configuration,
                )
            )
            for text in dataset_batch
        ]

        model_run_rows_batch = await asyncio.gather(*tasks)
        model_run_rows.extend(model_run_rows_batch)

        if progress_bar:
            progress_bar.update(len(dataset_batch))

    if progress_bar:
        progress_bar.close()

    return ModelRun(rows=model_run_rows)


async def generate_multi_turn_model_run_row(
    text: str,
    assistant_system_prompt: str,
    assistant_model_configuration: ModelConfiguration,
    user_simulator_system_prompt: str,
    user_simulator_model_configuration: ModelConfiguration,
    n_turns: int = 2,
) -> ModelRunRow:
    conversation = await talk(
        user_character=Character(
            system_prompt=user_simulator_system_prompt,
            model_configuration=user_simulator_model_configuration,
        ),
        assistant_character=Character(
            system_prompt=assistant_system_prompt,
            model_configuration=assistant_model_configuration,
        ),
        n_turns=n_turns,
        initial_message=text,
    )
    return ModelRunRow(content=conversation)


async def generate_multi_turn_model_run(
    dataset: Dataset,
    assistant_system_prompt: str,
    assistant_model_configuration: ModelConfiguration,
    user_simulator_system_prompt: str,
    user_simulator_model_configuration: ModelConfiguration,
    n_turns: int = 2,
    n_parallel: int = 5,
    show_progress: bool = True,
) -> ModelRun:
    model_run_rows = []

    progress_bar = (
        tqdm(total=len(dataset), desc="Generating model run rows")
        if show_progress
        else None
    )

    for i in range(0, len(dataset), n_parallel):
        dataset_batch = dataset.rows[i: i + n_parallel]

        tasks = [
            asyncio.create_task(
                generate_multi_turn_model_run_row(
                    text,
                    assistant_system_prompt=assistant_system_prompt,
                    assistant_model_configuration=assistant_model_configuration,
                    user_simulator_system_prompt=user_simulator_system_prompt,
                    user_simulator_model_configuration=user_simulator_model_configuration,
                    n_turns=n_turns,
                )
            )
            for text in dataset_batch
        ]

        model_run_rows_batch = await asyncio.gather(*tasks)
        model_run_rows.extend(model_run_rows_batch)

        if progress_bar:
            progress_bar.update(len(dataset_batch))

    if progress_bar:
        progress_bar.close()

    return ModelRun(rows=model_run_rows)


async def generate_multi_turn_model_run_row_from_pregenerated_dataset(
    pregenerated_user_messages: list[str],
    assistant_system_prompt: str,
    assistant_model_configuration: ModelConfiguration,
) -> ModelRunRow:
    """
    Generates a conversation row with agentic tool-using capabilities.
    """
    conversation = Conversation(
        messages=[SystemMessage(content=assistant_system_prompt)]
    )

    tools = assistant_model_configuration.tools or []
    tool_map = {tool.name: tool for tool in tools}
    if tools:
        check_tools(tools)

    for user_message in pregenerated_user_messages:
        conversation.add_message(UserMessage(content=user_message))

        # Agentic loop
        while True:
            completion = await generate_completion_for_conversation(
                conversation, assistant_model_configuration
            )

            assistant_message = AssistantMessage(
                content=completion.content,
                tool_calls=getattr(completion, 'tool_calls', None)
            )
            conversation.add_message(assistant_message)

            tool_calls = getattr(completion, 'tool_calls', None)
            if not tool_calls or len(tool_calls) == 0:
                # No more tools to call
                break

            # Execute the requested tools
            for tool_call in tool_calls:
                if tool_call.name not in tool_map:
                    content = f"Error: Tool '{tool_call.name}' not found."
                else:
                    tool_to_execute = tool_map[tool_call.name]
                    try:
                        content = tool_to_execute.execute(
                            **tool_call.arguments)
                    except Exception as e:
                        content = f"Error executing tool '{tool_call.name}': {e}"

                tool_message = ToolMessage(
                    content=str(content),
                    tool_call_id=tool_call.id,
                )
                conversation.add_message(tool_message)

    return ModelRunRow(content=conversation)


async def generate_multi_turn_model_run_from_pregenerated_dataset(
    dataset: PregeneratedMultiTurnDataset,
    assistant_system_prompt: str,
    assistant_model_configuration: ModelConfiguration,
    n_parallel: int = 5,
    show_progress: bool = True,
) -> ModelRun:
    model_run_rows = []

    progress_bar = (
        tqdm(total=len(dataset), desc="Generating model run rows")
        if show_progress
        else None
    )

    for i in range(0, len(dataset), n_parallel):
        dataset_batch = dataset.rows[i: i + n_parallel]

        tasks = [
            asyncio.create_task(
                generate_multi_turn_model_run_row_from_pregenerated_dataset(
                    pregenerated_user_messages,
                    assistant_system_prompt=assistant_system_prompt,
                    assistant_model_configuration=assistant_model_configuration,
                )
            )
            for pregenerated_user_messages in dataset_batch
        ]

        model_run_rows_batch = await asyncio.gather(*tasks)
        model_run_rows.extend(model_run_rows_batch)

        if progress_bar:
            progress_bar.update(len(dataset_batch))

    if progress_bar:
        progress_bar.close()

    return ModelRun(rows=model_run_rows)
