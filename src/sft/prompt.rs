//! Turns raw inference prompts into the Alpaca-style templates used for SFT.
//!
//! SFT records are trained with [`SftRecord::prompt_text`]: optional Context,
//! Instruction, and Input sections followed by `### Response:\n`. A raw prompt
//! such as `who is json?` is out of distribution for an SFT adapter, so this
//! module wraps it in the same template before tokenization.

use super::dataset::SftRecord;

pub const CODE_CONTINUATION_INSTRUCTION: &str = "Continue the following code naturally.";
pub const TEXT_CONTINUATION_INSTRUCTION: &str = "Continue the following text naturally.";

/// User-selectable prompt formatting mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PromptFormat {
    /// Already formatted Alpaca prompts pass through; code snippets use the
    /// code-continuation template; everything else becomes an instruction.
    #[default]
    Auto,
    /// Send the prompt unchanged.
    Raw,
    /// Wrap raw text in `### Instruction:` / `### Response:`.
    Instruction,
    /// Use the SFT code-continuation instruction with the raw text as `Input`.
    CodeContinuation,
    /// Use the SFT text-continuation instruction with the raw text as `Input`.
    TextContinuation,
}

/// Template actually applied to a prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptTemplate {
    Raw,
    Alpaca,
    Instruction,
    CodeContinuation,
    TextContinuation,
}

impl PromptFormat {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "raw" => Ok(Self::Raw),
            "instruction" | "instruct" | "alpaca" => Ok(Self::Instruction),
            "code" | "code-continuation" | "continue-code" => Ok(Self::CodeContinuation),
            "text" | "text-continuation" | "continue-text" => Ok(Self::TextContinuation),
            other => Err(format!(
                "invalid prompt format '{other}' (expected auto, raw, instruction, code, or text)"
            )),
        }
    }

    /// Stable lowercase name used by CLI reports and flags.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Raw => "raw",
            Self::Instruction => "instruction",
            Self::CodeContinuation => "code",
            Self::TextContinuation => "text",
        }
    }

    /// Short label for the TUI.
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Raw => "Raw",
            Self::Instruction => "Instruction",
            Self::CodeContinuation => "Code continuation",
            Self::TextContinuation => "Text continuation",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Auto => Self::Raw,
            Self::Raw => Self::Instruction,
            Self::Instruction => Self::CodeContinuation,
            Self::CodeContinuation => Self::TextContinuation,
            Self::TextContinuation => Self::Auto,
        }
    }
}

impl PromptTemplate {
    /// Stable lowercase name used by CLI reports.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Alpaca => "alpaca",
            Self::Instruction => "instruction",
            Self::CodeContinuation => "code_continuation",
            Self::TextContinuation => "text_continuation",
        }
    }

    /// Human-readable label for UI status messages.
    pub fn label(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Alpaca => "Alpaca (already formatted)",
            Self::Instruction => "Alpaca instruction",
            Self::CodeContinuation => "Alpaca code continuation",
            Self::TextContinuation => "Alpaca text continuation",
        }
    }
}

fn has_alpaca_header(raw: &str) -> bool {
    let trimmed = raw.trim_start();
    ["### Context:", "### Instruction:", "### Input:", "### Response:"]
        .iter()
        .any(|header| trimmed.starts_with(header))
}

/// Conservative heuristic for prompts that are code (or a code fragment).
pub fn looks_like_code(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.contains("```") {
        return true;
    }
    const STARTS: &[&str] = &[
        "fn ",
        "pub fn ",
        "async fn ",
        "impl ",
        "impl<",
        "struct ",
        "enum ",
        "trait ",
        "mod ",
        "use ",
        "let ",
        "const ",
        "static ",
        "type ",
        "macro_rules!",
        "def ",
        "class ",
        "import ",
        "from ",
        "function ",
        "export ",
        "var ",
        "package ",
        "func ",
        "return ",
        "if (",
        "for (",
        "while (",
        "switch (",
        "public ",
        "private ",
        "protected ",
        "#include",
        "#define",
        "select ",
        "create table",
        "<?xml",
        "<!doctype",
    ];
    if trimmed
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .any(|line| {
            let lower = line.to_ascii_lowercase();
            STARTS.iter().any(|prefix| lower.starts_with(prefix))
        })
    {
        return true;
    }
    let has_brace = trimmed.contains('{') || trimmed.contains('}');
    let has_semicolon = trimmed.contains(';');
    let has_code_operator = trimmed.contains("=>")
        || trimmed.contains("::")
        || trimmed.contains("->");
    if has_brace
        && (trimmed.ends_with('{')
            || has_semicolon
            || has_code_operator
            || trimmed.contains('\n'))
    {
        return true;
    }
    if has_code_operator && trimmed.contains('(') {
        return true;
    }
    if has_semicolon && trimmed.contains('(') && trimmed.contains('=') {
        return true;
    }
    false
}

/// True when generation should enable brace-completion stop detection.
pub fn code_mode_enabled(raw: &str, formatted: &str, template: PromptTemplate) -> bool {
    matches!(template, PromptTemplate::CodeContinuation)
        || looks_like_code(raw)
        || looks_like_code(formatted)
}

fn render_template(raw: &str, template: PromptTemplate) -> String {
    match template {
        PromptTemplate::Raw | PromptTemplate::Alpaca => raw.to_owned(),
        PromptTemplate::Instruction => SftRecord {
            instruction: raw.to_owned(),
            input: None,
            context: None,
            output: String::new(),
        }
        .prompt_text(),
        PromptTemplate::CodeContinuation => SftRecord {
            instruction: CODE_CONTINUATION_INSTRUCTION.to_owned(),
            input: Some(raw.to_owned()),
            context: None,
            output: String::new(),
        }
        .prompt_text(),
        PromptTemplate::TextContinuation => SftRecord {
            instruction: TEXT_CONTINUATION_INSTRUCTION.to_owned(),
            input: Some(raw.to_owned()),
            context: None,
            output: String::new(),
        }
        .prompt_text(),
    }
}

/// Applies `format` to `raw` and returns the model prompt plus the template
/// actually used. Prompts that already start with an Alpaca section are never
/// wrapped twice; a missing `### Response:` boundary is appended.
pub fn format_inference_prompt(raw: &str, format: PromptFormat) -> (String, PromptTemplate) {
    if has_alpaca_header(raw) {
        if raw.contains("### Response:") {
            let mut completed = raw.to_owned();
            if completed.trim_end().ends_with("### Response:") {
                completed = completed.trim_end().to_owned();
                completed.push('\n');
            }
            return (completed, PromptTemplate::Alpaca);
        }
        let mut completed = raw.trim_end().to_owned();
        completed.push_str("\n\n### Response:\n");
        return (completed, PromptTemplate::Alpaca);
    }
    let template = match format {
        PromptFormat::Auto => {
            if looks_like_code(raw) {
                PromptTemplate::CodeContinuation
            } else {
                PromptTemplate::Instruction
            }
        }
        PromptFormat::Raw => PromptTemplate::Raw,
        PromptFormat::Instruction => PromptTemplate::Instruction,
        PromptFormat::CodeContinuation => PromptTemplate::CodeContinuation,
        PromptFormat::TextContinuation => PromptTemplate::TextContinuation,
    };
    (render_template(raw, template), template)
}

#[cfg(test)]
mod tests {
    use super::{
        PromptFormat, PromptTemplate, code_mode_enabled, format_inference_prompt, looks_like_code,
    };

    #[test]
    fn code_mode_is_enabled_for_code_templates_and_code_like_text() {
        let (question, question_template) =
            format_inference_prompt("who is json?", PromptFormat::Auto);
        assert!(!code_mode_enabled("who is json?", &question, question_template));
        let (code, code_template) =
            format_inference_prompt("fn main() {", PromptFormat::Auto);
        assert!(code_mode_enabled("fn main() {", &code, code_template));
        let (text, text_template) =
            format_inference_prompt("once upon a time", PromptFormat::TextContinuation);
        assert!(!code_mode_enabled("once upon a time", &text, text_template));
        assert!(code_mode_enabled(
            "not code",
            "### Instruction:\nContinue the following code naturally.\n\n### Response:\n",
            PromptTemplate::CodeContinuation
        ));
    }

    #[test]
    fn auto_formats_questions_as_alpaca_instruction() {
        let (prompt, template) =
            format_inference_prompt("who is json?", PromptFormat::Auto);
        assert_eq!(template, PromptTemplate::Instruction);
        assert_eq!(
            prompt,
            "### Instruction:\nwho is json?\n\n### Response:\n"
        );
    }

    #[test]
    fn auto_formats_code_fragments_as_code_continuation() {
        for code in ["fn main() {", "    let x = 1;\n    x + 1", "def add(a, b):"] {
            assert!(looks_like_code(code), "expected code: {code:?}");
            let (prompt, template) =
                format_inference_prompt(code, PromptFormat::Auto);
            assert_eq!(template, PromptTemplate::CodeContinuation);
            assert_eq!(
                prompt,
                format!(
                    "### Instruction:\nContinue the following code naturally.\n\n### Input:\n{}\n\n### Response:\n",
                    code.trim()
                )
            );
        }
        assert!(!looks_like_code("who is json?"));
    }

    #[test]
    fn passed_alpaca_prompts_are_not_wrapped_twice() {
        let formatted =
            "### Context:\nYou are a Linux shell assistant.\n\n### Instruction:\nShow full info for /dev/sdg8\n\n### Response:\n";
        let (prompt, template) = format_inference_prompt(formatted, PromptFormat::Auto);
        assert_eq!(prompt, formatted);
        assert_eq!(template, PromptTemplate::Alpaca);

        let (completed, template) = format_inference_prompt(
            "### Instruction:\nShow full info\n\n### Response:",
            PromptFormat::Auto,
        );
        assert_eq!(
            completed,
            "### Instruction:\nShow full info\n\n### Response:\n"
        );
        assert_eq!(template, PromptTemplate::Alpaca);

        let (completed, template) =
            format_inference_prompt("### Instruction:\nShow full info", PromptFormat::Auto);
        assert_eq!(
            completed,
            "### Instruction:\nShow full info\n\n### Response:\n"
        );
        assert_eq!(template, PromptTemplate::Alpaca);
    }

    #[test]
    fn explicit_formats_and_cycle_behave_predictably() {
        let (raw, template) = format_inference_prompt("fn main() {", PromptFormat::Raw);
        assert_eq!(raw, "fn main() {");
        assert_eq!(template, PromptTemplate::Raw);

        let (instruction, template) =
            format_inference_prompt("fn main() {", PromptFormat::Instruction);
        assert_eq!(template, PromptTemplate::Instruction);
        assert_eq!(
            instruction,
            "### Instruction:\nfn main() {\n\n### Response:\n"
        );

        let (text, template) =
            format_inference_prompt("once upon a time", PromptFormat::TextContinuation);
        assert_eq!(template, PromptTemplate::TextContinuation);
        assert_eq!(
            text,
            "### Instruction:\nContinue the following text naturally.\n\n### Input:\nonce upon a time\n\n### Response:\n"
        );

        assert_eq!(PromptFormat::parse("AUTO").unwrap(), PromptFormat::Auto);
        assert_eq!(
            PromptFormat::parse("code-continuation").unwrap(),
            PromptFormat::CodeContinuation
        );
        assert!(PromptFormat::parse("nope").is_err());

        let mut format = PromptFormat::Auto;
        let mut seen = Vec::new();
        for _ in 0..5 {
            seen.push(format);
            format = format.next();
        }
        assert_eq!(
            seen,
            vec![
                PromptFormat::Auto,
                PromptFormat::Raw,
                PromptFormat::Instruction,
                PromptFormat::CodeContinuation,
                PromptFormat::TextContinuation
            ]
        );
        assert_eq!(format, PromptFormat::Auto);
    }
}
