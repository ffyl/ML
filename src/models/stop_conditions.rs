//! Centralized stop-condition monitoring for greedy generation.
//!
//! All decoders (cached, speculative, CLI, and TUI) evaluate the same stateful
//! monitor after each generated token. EOS has priority, then degenerate
//! whitespace/repetition, optional code-mode brace completion, and finally the
//! token budget (`max_tokens`).

use serde::{Deserialize, Serialize};

/// Reason why generation stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// The model emitted the EOS token.
    Eos,
    /// The requested number of new tokens was generated.
    MaxTokens,
    /// The output degenerated into a long run of whitespace/newlines.
    Whitespace,
    /// The output began looping a repeated token block.
    Repeat,
    /// In code mode, a generated closing brace returned brace depth to zero.
    BraceClose,
}

impl StopReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Eos => "eos",
            Self::MaxTokens => "max_tokens",
            Self::Whitespace => "whitespace",
            Self::Repeat => "repeat",
            Self::BraceClose => "brace_close",
        }
    }
}

/// Configuration shared by all generation paths.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StopOptions {
    /// Enable brace-depth completion detection (code prompts only).
    pub code_mode: bool,
}

/// A trailing whitespace run at least this long is considered degenerate.
pub const WHITESPACE_RUN_LIMIT: usize = 24;
/// A trailing run this many newlines or more is also degenerate.
pub const NEWLINE_RUN_LIMIT: usize = 4;
/// Repeat detection checks for 3 consecutive identical blocks of 4..=32
/// tokens (catching loops without tripping on normal Rust punctuation runs).
pub const REPEAT_BLOCK_MIN_TOKENS: usize = 4;
pub const REPEAT_BLOCK_MAX_TOKENS: usize = 32;
pub const REPEAT_BLOCK_REPETITIONS: usize = 3;

/// Stateful monitor; call [`StopMonitor::observe`] after tentatively appending
/// each generated token (decode the tentative token list before calling).
pub struct StopMonitor {
    options: StopOptions,
    initial_brace_depth: i32,
    brace_depth: i32,
}

impl StopMonitor {
    /// Creates a monitor and, in code mode, seeds brace depth from the prompt
    /// so a completion closing a block opened in the prompt is detected.
    pub fn new(options: StopOptions, prompt: &str) -> Self {
        let initial_brace_depth = if options.code_mode {
            rust_brace_depth(prompt, 0)
        } else {
            0
        };
        Self {
            options,
            initial_brace_depth,
            brace_depth: initial_brace_depth,
        }
    }

    pub fn options(&self) -> StopOptions {
        self.options
    }

    pub fn brace_depth(&self) -> i32 {
        self.brace_depth
    }

    /// Evaluates stop conditions after `token_id` was tentatively appended to
    /// `generated_tokens` and `generated_text` is the decoded text including
    /// that token. Returns `None` when generation should continue.
    ///
    /// `Eos` is checked first. Callers must not keep the EOS token, should keep
    /// a brace that triggered `BraceClose`, and should drop the trailing token
    /// that triggered `Whitespace`/`Repeat`.
    pub fn observe(
        &mut self,
        token_id: u32,
        eos_token_id: u32,
        generated_tokens: &[u32],
        generated_text: &str,
        max_new_tokens: usize,
    ) -> Option<StopReason> {
        if token_id == eos_token_id {
            return Some(StopReason::Eos);
        }
        if degenerate_whitespace(generated_text) {
            return Some(StopReason::Whitespace);
        }
        if repeated_tail(generated_tokens) {
            return Some(StopReason::Repeat);
        }
        if self.options.code_mode {
            let depth = rust_brace_depth(generated_text, self.initial_brace_depth);
            let closed = self.brace_depth > 0 && depth <= 0;
            self.brace_depth = depth;
            if closed {
                return Some(StopReason::BraceClose);
            }
        }
        if generated_tokens.len() >= max_new_tokens {
            return Some(StopReason::MaxTokens);
        }
        None
    }
}

fn degenerate_whitespace(text: &str) -> bool {
    let trailing: Vec<char> = text
        .chars()
        .rev()
        .take_while(|ch| ch.is_whitespace())
        .collect();
    if trailing.len() >= WHITESPACE_RUN_LIMIT {
        return true;
    }
    trailing.iter().filter(|ch| **ch == '\n').count() >= NEWLINE_RUN_LIMIT
}

fn repeated_tail(tokens: &[u32]) -> bool {
    for period in REPEAT_BLOCK_MIN_TOKENS..=REPEAT_BLOCK_MAX_TOKENS {
        let span = period * REPEAT_BLOCK_REPETITIONS;
        if tokens.len() < span {
            break;
        }
        let tail = &tokens[tokens.len() - span..];
        let block = &tail[..period];
        if (1..REPEAT_BLOCK_REPETITIONS)
            .all(|repeat| &tail[repeat * period..(repeat + 1) * period] == block)
        {
            return true;
        }
    }
    false
}

/// Counts `{` minus `}` in Rust-like source, ignoring line/block comments,
/// string/byte-string/raw-string literals, and char literals. Starts from
/// `initial_depth` so a prompt and its continuation share one depth.
pub fn rust_brace_depth(text: &str, initial_depth: i32) -> i32 {
    #[derive(Clone, Copy)]
    enum State {
        Normal,
        LineComment,
        BlockComment(usize),
        String,
        RawString(usize),
    }

    let bytes = text.as_bytes();
    let mut depth = initial_depth;
    let mut state = State::Normal;
    let mut index = 0;
    while index < bytes.len() {
        match state {
            State::Normal => {
                let byte = bytes[index];
                if byte == b'/' && bytes.get(index + 1) == Some(&b'/') {
                    state = State::LineComment;
                    index += 2;
                } else if byte == b'/' && bytes.get(index + 1) == Some(&b'*') {
                    state = State::BlockComment(1);
                    index += 2;
                } else if let Some((hash_count, next)) = raw_string_open(bytes, index) {
                    state = State::RawString(hash_count);
                    index = next;
                } else if byte == b'"' {
                    state = State::String;
                    index += 1;
                } else if byte == b'\'' {
                    if let Some(next) = char_literal_end(bytes, index) {
                        index = next;
                    } else {
                        index += 1;
                    }
                } else {
                    match byte {
                        b'{' => depth += 1,
                        b'}' => depth -= 1,
                        _ => {}
                    }
                    index += 1;
                }
            }
            State::LineComment => {
                if bytes[index] == b'\n' {
                    state = State::Normal;
                }
                index += 1;
            }
            State::BlockComment(nesting) => {
                if bytes[index] == b'/' && bytes.get(index + 1) == Some(&b'*') {
                    state = State::BlockComment(nesting + 1);
                    index += 2;
                } else if bytes[index] == b'*' && bytes.get(index + 1) == Some(&b'/') {
                    state = if nesting == 1 {
                        State::Normal
                    } else {
                        State::BlockComment(nesting - 1)
                    };
                    index += 2;
                } else {
                    index += 1;
                }
            }
            State::String => {
                if bytes[index] == b'\\' {
                    index = (index + 2).min(bytes.len());
                } else {
                    if bytes[index] == b'"' {
                        state = State::Normal;
                    }
                    index += 1;
                }
            }
            State::RawString(hash_count) => {
                if bytes[index] == b'"'
                    && bytes.len() >= index + 1 + hash_count
                    && bytes[index + 1..index + 1 + hash_count]
                        .iter()
                        .all(|byte| *byte == b'#')
                {
                    state = State::Normal;
                    index += 1 + hash_count;
                } else {
                    index += 1;
                }
            }
        }
    }
    depth
}

fn is_ident_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn raw_string_open(bytes: &[u8], index: usize) -> Option<(usize, usize)> {
    if index > 0 && is_ident_byte(bytes[index - 1]) {
        return None;
    }
    let r_index = match bytes[index] {
        b'r' => index,
        b'b' | b'c' if bytes.get(index + 1) == Some(&b'r') => index + 1,
        _ => return None,
    };
    let mut cursor = r_index + 1;
    while bytes.get(cursor) == Some(&b'#') {
        cursor += 1;
    }
    if bytes.get(cursor) != Some(&b'"') {
        return None;
    }
    Some((cursor - (r_index + 1), cursor + 1))
}

fn char_literal_end(bytes: &[u8], quote: usize) -> Option<usize> {
    let mut cursor = quote + 1;
    let first = *bytes.get(cursor)?;
    if first == b'\'' {
        return None;
    }
    if first == b'\\' {
        cursor += 1;
        if cursor >= bytes.len() {
            return None;
        }
        if bytes[cursor] == b'u' && bytes.get(cursor + 1) == Some(&b'{') {
            cursor += 2;
            while cursor < bytes.len() && bytes[cursor] != b'}' {
                cursor += 1;
            }
            if cursor >= bytes.len() {
                return None;
            }
            cursor += 1;
        } else {
            cursor += 1;
        }
    } else {
        let ch = std::str::from_utf8(&bytes[cursor..]).ok()?.chars().next()?;
        cursor += ch.len_utf8();
    }
    if bytes.get(cursor) == Some(&b'\'') {
        Some(cursor + 1)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EOS: u32 = 2;

    fn monitor(code_mode: bool, prompt: &str) -> StopMonitor {
        StopMonitor::new(StopOptions { code_mode }, prompt)
    }

    fn observe(
        monitor: &mut StopMonitor,
        tokens: &[u32],
        text: &str,
        max_new_tokens: usize,
    ) -> Option<StopReason> {
        monitor.observe(1, EOS, tokens, text, max_new_tokens)
    }

    #[test]
    fn eos_has_priority_over_every_other_stop_condition() {
        let mut monitor = monitor(true, "fn f() {");
        let tokens = [9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9];
        let text = format!("{}{}", "x".repeat(30), "\n\n\n\n");
        assert_eq!(
            monitor.observe(EOS, EOS, &tokens, &text, 4),
            Some(StopReason::Eos)
        );
        assert_eq!(StopReason::Eos.as_str(), "eos");
    }

    #[test]
    fn max_tokens_triggers_only_when_budget_is_reached() {
        let mut monitor = monitor(false, "");
        let tokens = [10];
        assert_eq!(observe(&mut monitor, &tokens, "a", 3), None);
        let tokens = [10, 11];
        assert_eq!(observe(&mut monitor, &tokens, "ab", 3), None);
        let tokens = [10, 11, 12];
        assert_eq!(
            observe(&mut monitor, &tokens, "abc", 3),
            Some(StopReason::MaxTokens)
        );
        assert_eq!(StopReason::MaxTokens.as_str(), "max_tokens");
    }

    #[test]
    fn whitespace_stops_on_degenerate_runs_but_not_normal_indentation() {
        let mut monitor = monitor(false, "");
        assert_eq!(observe(&mut monitor, &[1], "fn f() {\n    let x = 1;", 32), None);
        assert_eq!(observe(&mut monitor, &[1], "fn f() {\n        x\n    }", 32), None);
        assert_eq!(observe(&mut monitor, &[1], "text   ", 32), None);
        assert_eq!(
            observe(&mut monitor, &[1], &format!("text{}", " ".repeat(24)), 32),
            Some(StopReason::Whitespace)
        );
        assert_eq!(
            observe(&mut monitor, &[1], "text\n\n\n\n", 32),
            Some(StopReason::Whitespace)
        );
        assert_eq!(StopReason::Whitespace.as_str(), "whitespace");
    }

    #[test]
    fn repeat_stops_on_repeated_tail_blocks_but_not_distinct_code() {
        let mut monitor = monitor(true, "");
        let distinct = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        assert_eq!(observe(&mut monitor, &distinct, "code", 64), None);
        let mut repeating = vec![20; 8];
        repeating.extend([1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]);
        assert_eq!(
            observe(&mut monitor, &repeating, "code", 64),
            Some(StopReason::Repeat)
        );
        assert_eq!(StopReason::Repeat.as_str(), "repeat");
    }

    #[test]
    fn brace_close_supports_prompt_depth_and_nested_blocks_only_in_code_mode() {
        let mut code = monitor(true, "fn f() {\n");
        assert_eq!(observe(&mut code, &[1], "\n    if true {", 64), None);
        assert_eq!(code.brace_depth(), 2);
        assert_eq!(observe(&mut code, &[1, 2], "\n    if true {\n        x();", 64), None);
        assert_eq!(code.brace_depth(), 2);
        // Inner block close leaves depth 1; outer close returns to 0.
        assert_eq!(
            observe(&mut code, &[1, 2, 3], "\n    if true {\n        x();\n    }", 64),
            None
        );
        assert_eq!(
            observe(
                &mut code,
                &[1, 2, 3, 4],
                "\n    if true {\n        x();\n    }\n}",
                64
            ),
            Some(StopReason::BraceClose)
        );
        assert_eq!(StopReason::BraceClose.as_str(), "brace_close");

        let mut plain = monitor(false, "fn f() {");
        assert_eq!(
            observe(&mut plain, &[1], "\n    x();\n}", 64),
            None,
            "brace_close must be disabled outside code mode"
        );
    }

    #[test]
    fn rust_scanner_ignores_braces_in_comments_strings_chars_and_raw_strings() {
        let source = r####"
// } { } {
/* outer { /* inner } */ still comment { } */
let a = "} { \" }";
let b = '{';
let c = '\u{7b}';
let d = r#" } { } "#;
let e = br##" } { } "##;
let lifetime: &'static str = "}";
fn f() {
    if true {
    }
}
"####;
        assert_eq!(rust_brace_depth(source, 0), 0);
        assert_eq!(rust_brace_depth("fn f() {", 0), 1);
        assert_eq!(rust_brace_depth("fn f() {}", 0), 0);
        assert_eq!(rust_brace_depth("let s = \"{\";", 1), 1);
        assert_eq!(rust_brace_depth("let s = \"{\";", 0), 0);
        assert_eq!(rust_brace_depth("// }\n{", 0), 1);
        assert_eq!(rust_brace_depth("/* } /* } */ } */", 0), 0);
        assert_eq!(rust_brace_depth("r#\"}\"#", 0), 0);
        assert_eq!(rust_brace_depth("'}'", 0), 0);
        assert_eq!(rust_brace_depth("'\\''", 0), 0);
        assert_eq!(rust_brace_depth("let x: &'static str = \"}\";", 0), 0);
    }

    #[test]
    fn rust_code_with_braces_in_literals_does_not_false_trigger_brace_close() {
        let prompt = "fn f() {\n";
        let mut monitor = monitor(true, prompt);
        let prefix = "\n    let s = \"}\";\n    // }\n    let c = '}';\n    let raw = r#\"}\"#;";
        assert_eq!(observe(&mut monitor, &[1], prefix, 64), None);
        assert_eq!(monitor.brace_depth(), 1);
        let opened = format!("{prefix}\n    if true {{");
        assert_eq!(observe(&mut monitor, &[1, 2], &opened, 64), None);
        assert_eq!(monitor.brace_depth(), 2);
        let inner_closed = format!("{opened}\n    }}");
        assert_eq!(observe(&mut monitor, &[1, 2, 3], &inner_closed, 64), None);
        assert_eq!(monitor.brace_depth(), 1);
        let outer_closed = format!("{inner_closed}\n}}");
        assert_eq!(
            observe(&mut monitor, &[1, 2, 3, 4], &outer_closed, 64),
            Some(StopReason::BraceClose)
        );
    }
}
