"""Typer + Rich CLI interface for the Local Linux Hardware Q&A Assistant."""

from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
import typer

from hw_assistant.agent import HardwareQAAgent
from hw_assistant.capabilities import discover_capabilities
from hw_assistant.config import Settings

app = typer.Typer(help="Local Linux Hardware Q&A Assistant (Privacy-First, Allow-Listed Tool Execution)")
console = Console()


@app.command()
def capabilities() -> None:
    """Inspect discovered Linux hardware CLI tools and DynamicToolRegistry state."""
    from hw_assistant.capabilities import DynamicToolRegistry
    from hw_assistant.tools import TOOL_SPECS

    caps = discover_capabilities()
    reg = DynamicToolRegistry(caps, TOOL_SPECS)

    table = Table(title=f"Startup Capability Discovery (platform={caps.os_platform})")
    table.add_column("Tool / Backend")
    table.add_column("Path / Status")
    for binary, path in caps.binaries.items():
        if path:
            table.add_row(binary, f"[green]{path}[/green]")
        elif caps.windows_cim_available:
            table.add_row(binary, "[dim]N/A on Windows (handled by Windows CIM)[/dim]")
        else:
            table.add_row(binary, "[red]MISSING[/red]")
    if caps.windows_cim_available:
        table.add_row("windows_cim (Get-CimInstance)", f"[green]ACTIVE ({caps.powershell_path})[/green]")
    console.print(table)
    console.print(Panel(reg.build_context_notice(), title="Dynamic Tool Registry"))


@app.command()
def ask(
    question: str = typer.Argument(..., help="Hardware question to answer"),
    model: str = typer.Option("qwen2.5:7b", help="Local Ollama model (e.g. qwen2.5:7b, llama3.2:3b)"),
    offline: bool = typer.Option(True, help="Enforce strict on-device offline mode"),
) -> None:
    """Ask a single hardware question."""
    settings = Settings(ollama_model=model, offline_only=offline)
    agent = HardwareQAAgent(settings=settings)
    result = agent.ask(question)
    console.print(Panel(result.answer, title=f"Answer ({result.provider})"))
    if result.tools_invoked:
        console.print(f"[dim]Tools invoked: {', '.join(result.tools_invoked)}[/dim]")


@app.command()
def chat(
    model: str = typer.Option("qwen2.5:7b", help="Local Ollama model"),
    offline: bool = typer.Option(True, help="Enforce strict on-device offline mode"),
) -> None:
    """Start an interactive multi-turn hardware Q&A session."""
    settings = Settings(ollama_model=model, offline_only=offline)
    agent = HardwareQAAgent(settings=settings)
    console.print(
        Panel(
            f"Local Hardware Q&A Assistant ready (model={model}, offline_only={offline}).\n"
            "Type 'exit' or 'quit' to stop.",
            title="Asama Hardware Assistant",
        )
    )
    while True:
        user_input = typer.prompt("You")
        if user_input.strip().lower() in ("exit", "quit"):
            break
        res = agent.ask(user_input)
        console.print(f"[bold cyan]Assistant:[/bold cyan] {res.answer}")
        if res.tools_invoked or res.cache_hits:
            console.print(
                f"[dim]invoked={res.tools_invoked} | cache_hits={res.cache_hits}[/dim]"
            )


if __name__ == "__main__":
    app()
