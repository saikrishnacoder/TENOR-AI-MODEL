# MIE overview

The Mini Intelligence Engine (MIE) is a modular engine for running open-weight language models locally.

MIE's default model directory on Windows is %LOCALAPPDATA%\MIE\models.

The context management system stores conversation sessions in SQLite.

The tool execution framework supports six built-in tools: calculator, date and time, file metadata reader, safe document reader, structured JSON processor, and local knowledge search.

The evaluation engine keeps automated heuristic scores separate from human evaluation.
