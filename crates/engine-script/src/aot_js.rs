//! Compile-time Luau → Static JavaScript AOT Transpiler (`aot_js`).
//!
//! Designed for strict-CSP / no-`eval` / no-`new Function` environments such as:
//! - Xiaohongshu (小红书) Builder Hub Mini Tool offline `.zip` sandbox
//! - Bilibili Mini Game (`bl` runtime)
//! - Strict-CSP WebGPU H5 containers
//!
//! Translates project `.luau` scripts (including Luau type annotations, 1-based tables,
//! `local` / multi-assign, `function M:method(...)`, `if/elseif/else` statements & expressions,
//! `for` numeric & generic `pairs`/`ipairs` loops, `while`, `repeat..until`, compound assignments,
//! `and`/`or`/`not`/`#`/`..`/`//`/`^`, and `ctx.*` SDK calls) into strict-mode static JS
//! functions registered on `globalThis.__SPLAX_AOT_MODULES__` with ZERO `eval`, ZERO `new Function`,
//! ZERO `with`, and ZERO network calls.

use std::collections::BTreeMap;

/// Output of transpiling a project's Luau modules into a self-contained static JS bundle.
#[derive(Clone, Debug)]
pub struct AotJsBundle {
    pub js_source: String,
    pub module_names: Vec<String>,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
enum TokKind {
    Ident(String),
    Kw(String),
    Num(String),
    Str(String),
    Op(String),
    Eof,
}

#[derive(Clone, Debug)]
struct Tok {
    kind: TokKind,
    line: usize,
}

const KEYWORDS: &[&str] = &[
    "and", "break", "continue", "do", "else", "elseif", "end", "false", "for", "function", "if",
    "in", "local", "nil", "not", "or", "repeat", "return", "then", "true", "until", "while",
];

const JS_RESERVED: &[&str] = &[
    "await",
    "case",
    "catch",
    "class",
    "const",
    "debugger",
    "default",
    "delete",
    "enum",
    "export",
    "extends",
    "finally",
    "implements",
    "import",
    "instanceof",
    "interface",
    "let",
    "new",
    "package",
    "private",
    "protected",
    "public",
    "static",
    "super",
    "switch",
    "this",
    "throw",
    "try",
    "typeof",
    "var",
    "void",
    "with",
    "yield",
    "arguments",
    "eval",
];

fn mangle_ident(name: &str) -> String {
    if JS_RESERVED.contains(&name) {
        format!("__luau_{name}")
    } else {
        name.to_string()
    }
}

fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut out = Vec::new();

    let match_long_bracket = |idx: usize| -> Option<usize> {
        if idx >= len || bytes[idx] != b'[' {
            return None;
        }
        let mut j = idx + 1;
        while j < len && bytes[j] == b'=' {
            j += 1;
        }
        if j < len && bytes[j] == b'[' {
            Some(j - idx - 1)
        } else {
            None
        }
    };

    let read_long_string = |idx: &mut usize, line: &mut usize, eqs: usize| -> Result<String, String> {
        *idx += 2 + eqs;
        if *idx < len && bytes[*idx] == b'\r' {
            *idx += 1;
        }
        if *idx < len && bytes[*idx] == b'\n' {
            *idx += 1;
            *line += 1;
        }
        let start = *idx;
        let close = format!("]{}]", "=".repeat(eqs));
        let close_bytes = close.as_bytes();
        while *idx + close_bytes.len() <= len {
            if &bytes[*idx..*idx + close_bytes.len()] == close_bytes {
                let s = String::from_utf8_lossy(&bytes[start..*idx]).into_owned();
                *idx += close_bytes.len();
                return Ok(s);
            }
            if bytes[*idx] == b'\n' {
                *line += 1;
            }
            *idx += 1;
        }
        Err(format!("Unterminated long bracket string/comment at line {}", *line))
    };

    while i < len {
        let c = bytes[i];
        if c == b' ' || c == b'\t' || c == b'\r' {
            i += 1;
            continue;
        }
        if c == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        // Comments
        if c == b'-' && i + 1 < len && bytes[i + 1] == b'-' {
            i += 2;
            if let Some(eqs) = match_long_bracket(i) {
                let _ = read_long_string(&mut i, &mut line, eqs)?;
            } else {
                while i < len && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            continue;
        }
        // Long string [[...]]
        if let Some(eqs) = match_long_bracket(i) {
            let s = read_long_string(&mut i, &mut line, eqs)?;
            out.push(Tok {
                kind: TokKind::Str(s),
                line,
            });
            continue;
        }
        // Quoted string "..." or '...' or `...`
        if c == b'"' || c == b'\'' || c == b'`' {
            let q = c;
            let start_line = line;
            i += 1;
            let mut s = String::new();
            let mut closed = false;
            while i < len {
                let ch = bytes[i];
                if ch == b'\\' && i + 1 < len {
                    i += 1;
                    let esc = bytes[i];
                    match esc {
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        b'\\' => s.push('\\'),
                        b'"' => s.push('"'),
                        b'\'' => s.push('\''),
                        b'`' => s.push('`'),
                        b'0' => s.push('\0'),
                        b'\n' => {
                            line += 1;
                            s.push('\n');
                        }
                        other => s.push(other as char),
                    }
                    i += 1;
                    continue;
                }
                if ch == q {
                    i += 1;
                    closed = true;
                    break;
                }
                if ch == b'\n' {
                    line += 1;
                }
                // Preserve UTF-8 characters properly
                let rem = &src[i..];
                let next_char = rem.chars().next().unwrap();
                s.push(next_char);
                i += next_char.len_utf8();
            }
            if !closed {
                return Err(format!("Unterminated string literal at line {start_line}"));
            }
            out.push(Tok {
                kind: TokKind::Str(s),
                line: start_line,
            });
            continue;
        }
        // Numbers
        if c.is_ascii_digit() || (c == b'.' && i + 1 < len && bytes[i + 1].is_ascii_digit()) {
            let start = i;
            if c == b'0' && i + 1 < len && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X') {
                i += 2;
                while i < len && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                    i += 1;
                }
            } else if c == b'0' && i + 1 < len && (bytes[i + 1] == b'b' || bytes[i + 1] == b'B') {
                i += 2;
                while i < len && (bytes[i] == b'0' || bytes[i] == b'1' || bytes[i] == b'_') {
                    i += 1;
                }
            } else {
                while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                }
                if i < len && bytes[i] == b'.' && !(i + 1 < len && bytes[i + 1] == b'.') {
                    i += 1;
                    while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                        i += 1;
                    }
                }
                if i < len && (bytes[i] == b'e' || bytes[i] == b'E') {
                    i += 1;
                    if i < len && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                    }
                    while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                        i += 1;
                    }
                }
            }
            let raw = src[start..i].replace('_', "");
            out.push(Tok {
                kind: TokKind::Num(raw),
                line,
            });
            continue;
        }
        // Identifiers & Keywords
        if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &src[start..i];
            if KEYWORDS.contains(&word) {
                out.push(Tok {
                    kind: TokKind::Kw(word.to_string()),
                    line,
                });
            } else {
                out.push(Tok {
                    kind: TokKind::Ident(word.to_string()),
                    line,
                });
            }
            continue;
        }
        // 3-char ops
        if i + 3 <= len {
            let s3 = &src[i..i + 3];
            if matches!(s3, "..." | "..=" | "//=") {
                out.push(Tok {
                    kind: TokKind::Op(s3.to_string()),
                    line,
                });
                i += 3;
                continue;
            }
        }
        // 2-char ops
        if i + 2 <= len {
            let s2 = &src[i..i + 2];
            if matches!(
                s2,
                "==" | "~=" | "<=" | ">=" | ".." | "//" | "::" | "->" | "+=" | "-=" | "*=" | "/="
                    | "%=" | "^="
            ) {
                out.push(Tok {
                    kind: TokKind::Op(s2.to_string()),
                    line,
                });
                i += 2;
                continue;
            }
        }
        // 1-char ops
        let s1 = &src[i..i + 1];
        if matches!(
            s1,
            "+" | "-" | "*" | "/" | "%" | "^" | "#" | "<" | ">" | "=" | "(" | ")" | "{" | "}"
                | "[" | "]" | ";" | ":" | "," | "." | "?" | "|" | "&"
        ) {
            out.push(Tok {
                kind: TokKind::Op(s1.to_string()),
                line,
            });
            i += 1;
            continue;
        }
        return Err(format!("Unexpected character '{}' at line {line}", src[i..].chars().next().unwrap()));
    }

    out.push(Tok {
        kind: TokKind::Eof,
        line,
    });
    Ok(out)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
    tmp_id: usize,
}

impl Parser {
    fn new(toks: Vec<Tok>) -> Self {
        Self {
            toks,
            pos: 0,
            tmp_id: 0,
        }
    }

    fn fresh(&mut self, prefix: &str) -> String {
        self.tmp_id += 1;
        format!("__{prefix}{}", self.tmp_id)
    }

    fn peek(&self) -> &Tok {
        &self.toks[self.pos.min(self.toks.len() - 1)]
    }

    fn peek_n(&self, n: usize) -> &Tok {
        &self.toks[(self.pos + n).min(self.toks.len() - 1)]
    }

    fn next(&mut self) -> Tok {
        let t = self.peek().clone();
        if self.pos + 1 < self.toks.len() {
            self.pos += 1;
        }
        t
    }

    fn is_kw(&self, kw: &str) -> bool {
        matches!(&self.peek().kind, TokKind::Kw(k) if k == kw)
    }

    fn is_op(&self, op: &str) -> bool {
        matches!(&self.peek().kind, TokKind::Op(o) if o == op)
    }

    fn is_ident(&self, s: &str) -> bool {
        matches!(&self.peek().kind, TokKind::Ident(id) if id == s)
    }

    fn is_eof(&self) -> bool {
        matches!(self.peek().kind, TokKind::Eof)
    }

    fn eat_kw(&mut self, kw: &str) -> bool {
        if self.is_kw(kw) {
            self.next();
            true
        } else {
            false
        }
    }

    fn eat_op(&mut self, op: &str) -> bool {
        if self.is_op(op) {
            self.next();
            true
        } else {
            false
        }
    }

    fn expect_kw(&mut self, kw: &str) -> Result<(), String> {
        if self.eat_kw(kw) {
            Ok(())
        } else {
            Err(format!(
                "Expected keyword '{kw}', found {:?} at line {}",
                self.peek().kind,
                self.peek().line
            ))
        }
    }

    fn expect_op(&mut self, op: &str) -> Result<(), String> {
        if self.eat_op(op) {
            Ok(())
        } else {
            Err(format!(
                "Expected operator '{op}', found {:?} at line {}",
                self.peek().kind,
                self.peek().line
            ))
        }
    }

    fn expect_ident(&mut self) -> Result<String, String> {
        match &self.peek().kind {
            TokKind::Ident(_) => {
                if let TokKind::Ident(s) = self.next().kind {
                    Ok(s)
                } else {
                    unreachable!()
                }
            }
            _ => Err(format!(
                "Expected identifier, found {:?} at line {}",
                self.peek().kind,
                self.peek().line
            )),
        }
    }

    /// Skip a Luau type expression (handles unions, intersections, tables, generics, function types, optional `?`).
    fn skip_type_expr(&mut self) -> Result<(), String> {
        // Optional leading `|` or `&`
        let _ = self.eat_op("|") || self.eat_op("&");
        self.skip_simple_type()?;
        while self.eat_op("|") || self.eat_op("&") {
            self.skip_simple_type()?;
        }
        Ok(())
    }

    fn skip_balanced(&mut self, open: &str, close: &str) -> Result<(), String> {
        self.expect_op(open)?;
        let mut depth = 1usize;
        while !self.is_eof() && depth > 0 {
            if self.is_op(open) {
                depth += 1;
            } else if self.is_op(close) {
                depth -= 1;
            }
            self.next();
        }
        Ok(())
    }

    fn skip_simple_type(&mut self) -> Result<(), String> {
        if self.is_op("(") {
            self.skip_balanced("(", ")")?;
            if self.eat_op("->") {
                self.skip_type_expr()?;
            }
        } else if self.is_op("{") {
            self.skip_balanced("{", "}")?;
        } else if self.is_op("<") {
            self.skip_balanced("<", ">")?;
            if self.is_op("(") {
                self.skip_balanced("(", ")")?;
                if self.eat_op("->") {
                    self.skip_type_expr()?;
                }
            }
        } else if matches!(
            self.peek().kind,
            TokKind::Ident(_) | TokKind::Kw(_) | TokKind::Str(_)
        ) {
            let is_typeof = self.is_ident("typeof");
            self.next();
            if is_typeof && self.is_op("(") {
                self.skip_balanced("(", ")")?;
            } else {
                while self.eat_op(".") {
                    self.next();
                }
                if self.is_op("<") {
                    self.skip_balanced("<", ">")?;
                }
            }
        }
        while self.eat_op("?") {}
        if self.eat_op("->") {
            self.skip_type_expr()?;
        }
        Ok(())
    }

    fn skip_optional_type_annotation(&mut self) -> Result<(), String> {
        if self.eat_op(":") {
            self.skip_type_expr()?;
        }
        Ok(())
    }

    fn parse_block(&mut self, stop_kws: &[&str]) -> Result<String, String> {
        let mut stmts = Vec::new();
        while !self.is_eof() {
            if let TokKind::Kw(ref kw) = self.peek().kind {
                if stop_kws.contains(&kw.as_str()) {
                    break;
                }
            }
            if self.eat_op(";") {
                continue;
            }
            stmts.push(self.parse_stmt()?);
        }
        Ok(stmts.join("\n"))
    }

    fn parse_stmt(&mut self) -> Result<String, String> {
        // Skip Luau `export type Foo = ...` or `type Foo = ...`
        if self.is_ident("export")
            && matches!(&self.peek_n(1).kind, TokKind::Ident(s) if s == "type")
        {
            self.next();
            self.next();
            let _ = self.expect_ident()?;
            if self.is_op("<") {
                self.skip_balanced("<", ">")?;
            }
            self.expect_op("=")?;
            self.skip_type_expr()?;
            return Ok(String::new());
        }
        if self.is_ident("type")
            && matches!(self.peek_n(1).kind, TokKind::Ident(_))
            && (matches!(&self.peek_n(2).kind, TokKind::Op(o) if o == "=" || o == "<"))
        {
            self.next();
            let _ = self.expect_ident()?;
            if self.is_op("<") {
                self.skip_balanced("<", ">")?;
            }
            self.expect_op("=")?;
            self.skip_type_expr()?;
            return Ok(String::new());
        }

        if self.eat_kw("local") {
            return self.parse_local();
        }
        if self.eat_kw("function") {
            return self.parse_named_function();
        }
        if self.eat_kw("if") {
            return self.parse_if_stmt();
        }
        if self.eat_kw("while") {
            let cond = self.parse_expr()?;
            self.expect_kw("do")?;
            let body = self.parse_block(&["end"])?;
            self.expect_kw("end")?;
            return Ok(format!("while (__rt.truthy({cond})) {{\n{body}\n}}"));
        }
        if self.eat_kw("repeat") {
            let body = self.parse_block(&["until"])?;
            self.expect_kw("until")?;
            let cond = self.parse_expr()?;
            return Ok(format!("do {{\n{body}\n}} while (!__rt.truthy({cond}));"));
        }
        if self.eat_kw("for") {
            return self.parse_for();
        }
        if self.eat_kw("do") {
            let body = self.parse_block(&["end"])?;
            self.expect_kw("end")?;
            return Ok(format!("{{\n{body}\n}}"));
        }
        if self.eat_kw("return") {
            if self.is_eof()
                || self.is_op(";")
                || matches!(
                    &self.peek().kind,
                    TokKind::Kw(k) if matches!(k.as_str(), "end" | "else" | "elseif" | "until")
                )
            {
                let _ = self.eat_op(";");
                return Ok("return undefined;".to_string());
            }
            let mut vals = vec![self.parse_expr()?];
            while self.eat_op(",") {
                vals.push(self.parse_expr()?);
            }
            let _ = self.eat_op(";");
            if vals.len() == 1 {
                return Ok(format!("return {};", vals[0]));
            }
            return Ok(format!("return __rt.mret({});", vals.join(", ")));
        }
        if self.eat_kw("break") {
            return Ok("break;".to_string());
        }
        if self.eat_kw("continue") {
            return Ok("continue;".to_string());
        }

        // Assignment or expression statement (call)
        let first = self.parse_prefix_expr()?;
        // Compound assignment
        for op in ["+=", "-=", "*=", "/=", "%=", "^=", "..=", "//="] {
            if self.eat_op(op) {
                let rhs = self.parse_expr()?;
                return Ok(match op {
                    "..=" => format!("{first} = __rt.concat({first}, {rhs});"),
                    "^=" => format!("{first} = Math.pow({first}, {rhs});"),
                    "//=" => format!("{first} = Math.floor({first} / {rhs});"),
                    simple => format!("{first} {simple} ({rhs});"),
                });
            }
        }
        if self.is_op(",") || self.is_op("=") {
            let mut lhs = vec![first];
            while self.eat_op(",") {
                lhs.push(self.parse_prefix_expr()?);
            }
            self.expect_op("=")?;
            let mut rhs = vec![self.parse_expr()?];
            while self.eat_op(",") {
                rhs.push(self.parse_expr()?);
            }
            if lhs.len() == 1 && rhs.len() == 1 {
                return Ok(format!("{} = __rt.first({});", lhs[0], rhs[0]));
            }
            let tmp = self.fresh("assign");
            let mut code = format!("var {tmp} = __rt.collect([{}]);", rhs.join(", "));
            for (idx, target) in lhs.iter().enumerate() {
                code.push_str(&format!("\n{target} = {tmp}[{idx}];"));
            }
            return Ok(code);
        }
        Ok(format!("{first};"))
    }

    fn parse_local(&mut self) -> Result<String, String> {
        if self.eat_kw("function") {
            let raw = self.expect_ident()?;
            let name = mangle_ident(&raw);
            let fn_js = self.parse_func_body(false)?;
            return Ok(format!("let {name} = {fn_js};"));
        }
        let mut names = Vec::new();
        loop {
            let raw = self.expect_ident()?;
            self.skip_optional_type_annotation()?;
            names.push(mangle_ident(&raw));
            if !self.eat_op(",") {
                break;
            }
        }
        if !self.eat_op("=") {
            return Ok(names
                .iter()
                .map(|n| format!("let {n} = undefined;"))
                .collect::<Vec<_>>()
                .join("\n"));
        }
        let mut vals = vec![self.parse_expr()?];
        while self.eat_op(",") {
            vals.push(self.parse_expr()?);
        }
        if names.len() == 1 && vals.len() == 1 {
            return Ok(format!("let {} = __rt.first({});", names[0], vals[0]));
        }
        let tmp = self.fresh("loc");
        let mut code = format!("const {tmp} = __rt.collect([{}]);", vals.join(", "));
        for (idx, n) in names.iter().enumerate() {
            code.push_str(&format!("\nlet {n} = {tmp}[{idx}];"));
        }
        Ok(code)
    }

    fn parse_named_function(&mut self) -> Result<String, String> {
        let mut path = vec![mangle_ident(&self.expect_ident()?)];
        while self.eat_op(".") {
            path.push(self.expect_ident()?);
        }
        let mut is_method = false;
        if self.eat_op(":") {
            path.push(self.expect_ident()?);
            is_method = true;
        }
        let fn_js = self.parse_func_body(is_method)?;
        if path.len() == 1 {
            Ok(format!("var {} = {};", path[0], fn_js))
        } else {
            let mut target = path[0].clone();
            for seg in &path[1..] {
                target.push_str(&format!("[{}]", serde_json::to_string(seg).unwrap()));
            }
            Ok(format!("{target} = {fn_js};"))
        }
    }

    fn parse_func_body(&mut self, is_method: bool) -> Result<String, String> {
        if self.is_op("<") {
            self.skip_balanced("<", ">")?;
        }
        self.expect_op("(")?;
        let mut params = Vec::new();
        if is_method {
            params.push("self".to_string());
        }
        let mut has_varargs = false;
        if !self.is_op(")") {
            loop {
                if self.eat_op("...") {
                    self.skip_optional_type_annotation()?;
                    has_varargs = true;
                    break;
                }
                let p = self.expect_ident()?;
                self.skip_optional_type_annotation()?;
                params.push(mangle_ident(&p));
                if !self.eat_op(",") {
                    break;
                }
            }
        }
        self.expect_op(")")?;
        self.skip_optional_type_annotation()?;
        if has_varargs {
            params.push("...__varargs".to_string());
        }
        let body = self.parse_block(&["end"])?;
        self.expect_kw("end")?;
        Ok(format!("(function({}) {{\n{}\n}})", params.join(", "), body))
    }

    fn parse_if_stmt(&mut self) -> Result<String, String> {
        let cond = self.parse_expr()?;
        self.expect_kw("then")?;
        let then_body = self.parse_block(&["elseif", "else", "end"])?;
        let mut out = format!("if (__rt.truthy({cond})) {{\n{then_body}\n}}");
        while self.eat_kw("elseif") {
            let c = self.parse_expr()?;
            self.expect_kw("then")?;
            let b = self.parse_block(&["elseif", "else", "end"])?;
            out.push_str(&format!(" else if (__rt.truthy({c})) {{\n{b}\n}}"));
        }
        if self.eat_kw("else") {
            let b = self.parse_block(&["end"])?;
            out.push_str(&format!(" else {{\n{b}\n}}"));
        }
        self.expect_kw("end")?;
        Ok(out)
    }

    fn parse_for(&mut self) -> Result<String, String> {
        let first = self.expect_ident()?;
        self.skip_optional_type_annotation()?;
        if self.eat_op("=") {
            let var = mangle_ident(&first);
            let start = self.parse_expr()?;
            self.expect_op(",")?;
            let stop = self.parse_expr()?;
            let step = if self.eat_op(",") {
                self.parse_expr()?
            } else {
                "1".to_string()
            };
            self.expect_kw("do")?;
            let body = self.parse_block(&["end"])?;
            self.expect_kw("end")?;
            let st_v = self.fresh("step");
            let lim_v = self.fresh("lim");
            return Ok(format!(
                "{{ const {lim_v} = Number({stop}), {st_v} = Number({step}); for (let {var} = Number({start}); {st_v} >= 0 ? {var} <= {lim_v} : {var} >= {lim_v}; {var} += {st_v}) {{\n{body}\n}} }}"
            ));
        }

        // Generic `for k, v in iter do ... end`
        let mut vars = vec![mangle_ident(&first)];
        while self.eat_op(",") {
            let id = self.expect_ident()?;
            self.skip_optional_type_annotation()?;
            vars.push(mangle_ident(&id));
        }
        self.expect_kw("in")?;
        let mut iters = vec![self.parse_expr()?];
        while self.eat_op(",") {
            iters.push(self.parse_expr()?);
        }
        self.expect_kw("do")?;
        let body = self.parse_block(&["end"])?;
        self.expect_kw("end")?;
        let item_tmp = self.fresh("row");
        let mut unpack = String::new();
        for (idx, v) in vars.iter().enumerate() {
            unpack.push_str(&format!("let {v} = {item_tmp}[{idx}];\n"));
        }
        Ok(format!(
            "for (const {item_tmp} of __rt.iter({})) {{\n{unpack}{body}\n}}",
            iters[0]
        ))
    }

    fn parse_expr(&mut self) -> Result<String, String> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<String, String> {
        let mut left = self.parse_and()?;
        while self.eat_kw("or") {
            let right = self.parse_and()?;
            let tmp = self.fresh("or");
            left = format!("((function({tmp}) {{ return __rt.truthy({tmp}) ? {tmp} : ({right}); }})({left}))");
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> Result<String, String> {
        let mut left = self.parse_cmp()?;
        while self.eat_kw("and") {
            let right = self.parse_cmp()?;
            let tmp = self.fresh("and");
            left = format!("((function({tmp}) {{ return __rt.truthy({tmp}) ? ({right}) : {tmp}; }})({left}))");
        }
        Ok(left)
    }

    fn parse_cmp(&mut self) -> Result<String, String> {
        let mut left = self.parse_concat()?;
        loop {
            let op = match &self.peek().kind {
                TokKind::Op(o) if matches!(o.as_str(), "==" | "~=" | "<=" | ">=" | "<" | ">") => {
                    o.clone()
                }
                _ => break,
            };
            self.next();
            let right = self.parse_concat()?;
            let js_op = match op.as_str() {
                "==" => "===",
                "~=" => "!==",
                other => other,
            };
            left = format!("({left} {js_op} {right})");
        }
        Ok(left)
    }

    fn parse_concat(&mut self) -> Result<String, String> {
        let mut left = self.parse_add()?;
        if self.eat_op("..") {
            let right = self.parse_concat()?;
            left = format!("__rt.concat({left}, {right})");
        }
        Ok(left)
    }

    fn parse_add(&mut self) -> Result<String, String> {
        let mut left = self.parse_mul()?;
        while self.is_op("+") || self.is_op("-") {
            let op = if self.eat_op("+") { "+" } else { self.next(); "-" };
            let right = self.parse_mul()?;
            left = format!("({left} {op} {right})");
        }
        Ok(left)
    }

    fn parse_mul(&mut self) -> Result<String, String> {
        let mut left = self.parse_unary()?;
        loop {
            let op = match &self.peek().kind {
                TokKind::Op(o) if matches!(o.as_str(), "*" | "/" | "//" | "%") => o.clone(),
                _ => break,
            };
            self.next();
            let right = self.parse_unary()?;
            left = if op == "//" {
                format!("Math.floor({left} / {right})")
            } else {
                format!("({left} {op} {right})")
            };
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<String, String> {
        if self.eat_kw("not") {
            let e = self.parse_unary()?;
            return Ok(format!("(!__rt.truthy({e}))"));
        }
        if self.eat_op("-") {
            let e = self.parse_unary()?;
            return Ok(format!("(-({e}))"));
        }
        if self.eat_op("#") {
            let e = self.parse_unary()?;
            return Ok(format!("__rt.len({e})"));
        }
        self.parse_pow()
    }

    fn parse_pow(&mut self) -> Result<String, String> {
        let mut base = self.parse_simple_expr()?;
        while self.eat_op("::") {
            self.skip_type_expr()?;
        }
        if self.eat_op("^") {
            let exp = self.parse_unary()?;
            base = format!("Math.pow({base}, {exp})");
        }
        Ok(base)
    }

    fn parse_simple_expr(&mut self) -> Result<String, String> {
        if self.eat_kw("nil") {
            return Ok("undefined".to_string());
        }
        if self.eat_kw("true") {
            return Ok("true".to_string());
        }
        if self.eat_kw("false") {
            return Ok("false".to_string());
        }
        if self.eat_op("...") {
            return Ok("__rt.mret(...__varargs)".to_string());
        }
        if let TokKind::Num(_) = self.peek().kind {
            if let TokKind::Num(n) = self.next().kind {
                return Ok(n);
            }
        }
        if let TokKind::Str(_) = self.peek().kind {
            if let TokKind::Str(s) = self.next().kind {
                return Ok(serde_json::to_string(&s).unwrap());
            }
        }
        if self.is_op("{") {
            return self.parse_table();
        }
        if self.eat_kw("function") {
            return self.parse_func_body(false);
        }
        if self.eat_kw("if") {
            let mut out = format!("(__rt.truthy({}) ? (", self.parse_expr()?);
            self.expect_kw("then")?;
            out.push_str(&format!("{}) : ", self.parse_expr()?));
            while self.eat_kw("elseif") {
                out.push_str(&format!("(__rt.truthy({}) ? (", self.parse_expr()?));
                self.expect_kw("then")?;
                out.push_str(&format!("{}) : ", self.parse_expr()?));
            }
            self.expect_kw("else")?;
            out.push_str(&format!("({}))", self.parse_expr()?));
            return Ok(out);
        }
        self.parse_prefix_expr()
    }

    fn parse_prefix_expr(&mut self) -> Result<String, String> {
        let mut expr = if self.eat_op("(") {
            let inner = self.parse_expr()?;
            self.expect_op(")")?;
            format!("({inner})")
        } else {
            let id = self.expect_ident()?;
            mangle_ident(&id)
        };

        loop {
            if self.eat_op(".") {
                let prop = self.expect_ident()?;
                expr = format!("{expr}[{}]", serde_json::to_string(&prop).unwrap());
            } else if self.eat_op("[") {
                let key = self.parse_expr()?;
                self.expect_op("]")?;
                expr = format!("{expr}[{key}]");
            } else if self.eat_op(":") {
                let method = self.expect_ident()?;
                let args = self.parse_call_args()?;
                let obj = self.fresh("obj");
                let args_tail = if args.is_empty() {
                    String::new()
                } else {
                    format!(", {}", args.join(", "))
                };
                expr = format!(
                    "((function({obj}) {{ return {obj}[{}]({obj}{args_tail}); }})({expr}))",
                    serde_json::to_string(&method).unwrap()
                );
            } else if self.is_op("(")
                || self.is_op("{")
                || matches!(self.peek().kind, TokKind::Str(_))
            {
                let args = self.parse_call_args()?;
                expr = format!("{expr}({})", args.join(", "));
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_call_args(&mut self) -> Result<Vec<String>, String> {
        if self.eat_op("(") {
            let mut args = Vec::new();
            if !self.is_op(")") {
                loop {
                    args.push(self.parse_expr()?);
                    if !self.eat_op(",") {
                        break;
                    }
                }
            }
            self.expect_op(")")?;
            Ok(args)
        } else if self.is_op("{") {
            Ok(vec![self.parse_table()?])
        } else if let TokKind::Str(_) = self.peek().kind {
            if let TokKind::Str(s) = self.next().kind {
                Ok(vec![serde_json::to_string(&s).unwrap()])
            } else {
                unreachable!()
            }
        } else {
            Err(format!(
                "Expected function call arguments at line {}",
                self.peek().line
            ))
        }
    }

    fn parse_table(&mut self) -> Result<String, String> {
        self.expect_op("{")?;
        let mut arr = Vec::new();
        let mut kv = Vec::new();
        while !self.is_op("}") && !self.is_eof() {
            if self.eat_op("[") {
                let k = self.parse_expr()?;
                self.expect_op("]")?;
                self.expect_op("=")?;
                let v = self.parse_expr()?;
                kv.push(format!("[{k}, {v}]"));
            } else if matches!(self.peek().kind, TokKind::Ident(_))
                && matches!(&self.peek_n(1).kind, TokKind::Op(o) if o == "=")
            {
                let k = self.expect_ident()?;
                self.expect_op("=")?;
                let v = self.parse_expr()?;
                kv.push(format!("[{}, {v}]", serde_json::to_string(&k).unwrap()));
            } else {
                arr.push(self.parse_expr()?);
            }
            if !self.eat_op(",") && !self.eat_op(";") {
                break;
            }
        }
        self.expect_op("}")?;
        Ok(format!("__rt.tbl([{}], [{}])", arr.join(", "), kv.join(", ")))
    }
}

/// Transpile a single Luau module source into a strict-mode static JS function body
/// (zero `eval`, zero `new Function`, zero `with`).
pub fn transpile_luau_module_to_js(module_name: &str, luau_source: &str) -> Result<String, String> {
    let toks = tokenize(luau_source)
        .map_err(|e| format!("Luau AOT lex error in '{module_name}': {e}"))?;
    let mut parser = Parser::new(toks);
    let body = parser
        .parse_block(&[])
        .map_err(|e| format!("Luau AOT parse error in '{module_name}': {e}"))?;
    Ok(format!(
        r#"function(__env, __rt) {{
  "use strict";
  var math = __env.math, string = __env.string, table = __env.table,
      pairs = __env.pairs, ipairs = __env.ipairs, tostring = __env.tostring,
      tonumber = __env.tonumber, type = __env.type, __luau_typeof = __env.typeof,
      print = __env.print, error = __env.error, assert = __env.assert,
      pcall = __env.pcall, select = __env.select, unpack = __env.unpack,
      require = __env.require, next = __env.next, rawget = __env.rawget, rawset = __env.rawset;
  var __varargs = [];
{body}
}}"#
    ))
}

/// Transpile a map of normalized Luau modules (`"autoloads/game_manager"` -> source) into a
/// self-contained, strict-CSP static JS file (`luau_aot_bundle.js`) usable in both DOM WebViews
/// (Xiaohongshu MiniTool) and DOM-less Mini Game runtimes (Bilibili MiniGame).
pub fn transpile_project_scripts_to_static_js(
    modules: &BTreeMap<String, String>,
) -> Result<AotJsBundle, String> {
    let mut module_names = Vec::with_capacity(modules.len());
    let mut entries = Vec::with_capacity(modules.len());
    let mut warnings = Vec::new();

    for (name, src) in modules {
        match transpile_luau_module_to_js(name, src) {
            Ok(fn_js) => {
                module_names.push(name.clone());
                entries.push(format!(
                    "  {}: {}",
                    serde_json::to_string(name).unwrap(),
                    fn_js
                ));
            }
            Err(err) => {
                warnings.push(err);
            }
        }
    }

    let js_source = format!(
        r##"// Auto-generated by SplaX Compile-Time Luau -> Static JS AOT Transpiler
// Strict-CSP compliant: static ahead-of-time JS bundle, offline-only.
(function (root) {{
  "use strict";

  var MRET_KEY = "__splax_mret__";

  function mret() {{
    var vals = [];
    for (var i = 0; i < arguments.length; i++) vals.push(arguments[i]);
    var box = {{}};
    box[MRET_KEY] = vals;
    return box;
  }}

  function first(v) {{
    return v && typeof v === "object" && MRET_KEY in v ? v[MRET_KEY][0] : v;
  }}

  function collect(arr) {{
    var out = [];
    for (var i = 0; i < arr.length; i++) {{
      var v = arr[i];
      if (i === arr.length - 1 && v && typeof v === "object" && MRET_KEY in v) {{
        var mv = v[MRET_KEY];
        for (var j = 0; j < mv.length; j++) out.push(mv[j]);
      }} else {{
        out.push(first(v));
      }}
    }}
    return out;
  }}

  function truthy(v) {{
    return v !== false && v !== null && v !== undefined;
  }}

  function len(v) {{
    if (typeof v === "string") return v.length;
    if (Array.isArray(v)) return v.length;
    if (v && typeof v === "object") {{
      var n = 0;
      while (v[n + 1] !== undefined && v[n + 1] !== null) n++;
      return n;
    }}
    return 0;
  }}

  function concat(a, b) {{
    return String(a === undefined ? "nil" : a) + String(b === undefined ? "nil" : b);
  }}

  function tbl(arr, kv) {{
    var o = {{}};
    if (arr) {{
      for (var i = 0; i < arr.length; i++) o[i + 1] = arr[i];
    }}
    if (kv) {{
      for (var j = 0; j < kv.length; j++) o[kv[j][0]] = kv[j][1];
    }}
    return o;
  }}

  function iter(v) {{
    if (Array.isArray(v)) return v;
    return [];
  }}

  var rt = {{
    mret: mret,
    first: first,
    collect: collect,
    truthy: truthy,
    len: len,
    concat: concat,
    tbl: tbl,
    iter: iter
  }};

  function makeEnv(logs, sourceName, loader) {{
    var mathLib = {{
      abs: Math.abs, acos: Math.acos, asin: Math.asin, atan: Math.atan, atan2: Math.atan2,
      ceil: Math.ceil, cos: Math.cos, deg: function (r) {{ return (r * 180) / Math.PI; }},
      exp: Math.exp, floor: Math.floor, fmod: function (a, b) {{ return a % b; }},
      huge: Infinity, log: function (x, b) {{ return b === undefined ? Math.log(x) : Math.log(x) / Math.log(b); }},
      max: Math.max, min: Math.min, pi: Math.PI, pow: Math.pow,
      rad: function (d) {{ return (d * Math.PI) / 180; }},
      random: function (a, b) {{
        if (a === undefined) return Math.random();
        if (b === undefined) return Math.floor(Math.random() * a) + 1;
        return Math.floor(Math.random() * (b - a + 1)) + a;
      }},
      round: Math.round, sign: Math.sign, sin: Math.sin, sqrt: Math.sqrt, tan: Math.tan,
      clamp: function (v, lo, hi) {{ return Math.max(lo, Math.min(hi, v)); }},
      lerp: function (a, b, t) {{ return a + (b - a) * t; }}
    }};
    var tableLib = {{
      insert: function (t, posOrVal, maybeVal) {{
        var n = len(t);
        if (maybeVal === undefined) {{ t[n + 1] = posOrVal; }}
        else {{
          for (var i = n; i >= posOrVal; i--) t[i + 1] = t[i];
          t[posOrVal] = maybeVal;
        }}
      }},
      remove: function (t, pos) {{
        var n = len(t);
        if (n === 0) return undefined;
        var idx = pos === undefined ? n : pos;
        var val = t[idx];
        for (var i = idx; i < n; i++) t[i] = t[i + 1];
        delete t[n];
        return val;
      }},
      concat: function (t, sep) {{
        var s = sep === undefined ? "" : String(sep);
        var parts = [];
        var n = len(t);
        for (var i = 1; i <= n; i++) parts.push(String(t[i] === undefined ? "" : t[i]));
        return parts.join(s);
      }},
      find: function (t, val) {{
        var n = len(t);
        for (var i = 1; i <= n; i++) if (t[i] === val) return i;
        return undefined;
      }},
      clear: function (t) {{
        for (var k in t) if (Object.prototype.hasOwnProperty.call(t, k)) delete t[k];
      }}
    }};
    var stringLib = {{
      len: function (s) {{ return String(s).length; }},
      lower: function (s) {{ return String(s).toLowerCase(); }},
      upper: function (s) {{ return String(s).toUpperCase(); }},
      rep: function (s, n) {{ return String(s).repeat(Math.max(0, Math.floor(n))); }},
      reverse: function (s) {{ return String(s).split("").reverse().join(""); }},
      sub: function (s, i, j) {{
        var str = String(s);
        var a = i < 0 ? str.length + i : i - 1;
        var b = j === undefined ? str.length : (j < 0 ? str.length + j + 1 : j);
        return str.slice(Math.max(0, a), Math.max(0, b));
      }},
      format: function (fmt) {{
        var args = [];
        for (var a = 1; a < arguments.length; a++) args.push(arguments[a]);
        var idx = 0;
        return String(fmt).replace(/%([0-9.]*[dfsxX%])/g, function (_m, spec) {{
          if (spec === "%") return "%";
          var v = args[idx++];
          if (spec.indexOf("d") >= 0) return String(Math.trunc(Number(v || 0)));
          if (spec.indexOf("f") >= 0) {{
            var p = spec.match(/\.(\d+)f/);
            return Number(v || 0).toFixed(p ? Number(p[1]) : 6);
          }}
          return String(v === undefined ? "nil" : v);
        }});
      }}
    }};

    return {{
      math: mathLib,
      table: tableLib,
      string: stringLib,
      pairs: function (t) {{
        var out = [];
        if (t && typeof t === "object") {{
          var keys = Object.keys(t);
          for (var i = 0; i < keys.length; i++) out.push([keys[i], t[keys[i]]]);
        }}
        return out;
      }},
      ipairs: function (t) {{
        var out = [];
        if (t && typeof t === "object") {{
          var i = 1;
          while (t[i] !== undefined && t[i] !== null) {{
            out.push([i, t[i]]);
            i++;
          }}
        }}
        return out;
      }},
      tostring: function (v) {{ return v === undefined || v === null ? "nil" : String(v); }},
      tonumber: function (v, base) {{
        var n = base ? parseInt(String(v), base) : Number(v);
        return isNaN(n) ? undefined : n;
      }},
      type: function (v) {{
        if (v === undefined || v === null) return "nil";
        if (typeof v === "boolean") return "boolean";
        if (typeof v === "number") return "number";
        if (typeof v === "string") return "string";
        if (typeof v === "function") return "function";
        return "table";
      }},
      typeof: function (v) {{
        if (v === undefined || v === null) return "nil";
        return typeof v === "object" ? "table" : typeof v;
      }},
      print: function () {{
        var parts = [];
        for (var i = 0; i < arguments.length; i++) parts.push(String(arguments[i]));
        logs.push({{ level: "info", source: sourceName, message: parts.join("\t") }});
      }},
      error: function (msg) {{ throw new Error(String(msg || "Luau error")); }},
      assert: function (cond, msg) {{ if (!truthy(cond)) throw new Error(String(msg || "assertion failed")); return cond; }},
      pcall: function (fn) {{
        var args = [];
        for (var i = 1; i < arguments.length; i++) args.push(arguments[i]);
        try {{
          var res = fn.apply(null, args);
          return mret(true, first(res));
        }} catch (e) {{
          return mret(false, String(e && e.message ? e.message : e));
        }}
      }},
      select: function (idx) {{
        if (idx === "#") return arguments.length - 1;
        return arguments[Number(idx)];
      }},
      unpack: function (t) {{
        var arr = [];
        var n = len(t);
        for (var i = 1; i <= n; i++) arr.push(t[i]);
        return mret.apply(null, arr);
      }},
      next: function (t, k) {{
        var keys = Object.keys(t || {{}});
        if (k === undefined) return keys.length ? mret(keys[0], t[keys[0]]) : undefined;
        var pos = keys.indexOf(String(k));
        return pos >= 0 && pos + 1 < keys.length ? mret(keys[pos + 1], t[keys[pos + 1]]) : undefined;
      }},
      rawget: function (t, k) {{ return t ? t[k] : undefined; }},
      rawset: function (t, k, v) {{ if (t) t[k] = v; return t; }},
      require: function (modName) {{
        var norm = String(modName || "").replace(/^@game\//, "").replace(/\.luau$/, "");
        return loader(norm);
      }}
    }};
  }}

  var MODULES = {{
{modules_body}
  }};

  function createRuntime(hostHooks) {{
    var hooks = hostHooks || {{}};
    var loaded = {{}};
    var gameState = {{}};
    var autoloadStates = {{}};
    var entityStates = {{}};
    var busListeners = [];
    var logs = [];
    var simTime = 0;

    function loadModule(name) {{
      if (Object.prototype.hasOwnProperty.call(loaded, name)) return loaded[name];
      var fn = MODULES[name];
      if (!fn) return {{}};
      var env = makeEnv(logs, name, loadModule);
      var mod = first(fn(env, rt)) || {{}};
      loaded[name] = mod;
      return mod;
    }}

    function makeCtx(ownerId, sourceName, dt) {{
      return {{
        owner: ownerId,
        dt: dt || 0,
        sim_time: simTime,
        game_state: gameState,
        log: function (msg) {{
          logs.push({{ level: "info", source: sourceName, message: String(msg) }});
          if (hooks.onLog) hooks.onLog(sourceName, String(msg));
        }},
        warn: function (msg) {{
          logs.push({{ level: "warn", source: sourceName, message: String(msg) }});
          if (hooks.onLog) hooks.onLog(sourceName, "[warn] " + String(msg));
        }},
        ui: {{
          set_text: function (id, txt) {{ if (hooks.onUiSetText) hooks.onUiSetText(String(id), String(txt)); }},
          set_progress: function (id, val) {{ if (hooks.onUiSetProgress) hooks.onUiSetProgress(String(id), Number(val)); }},
          set_visible: function (id, vis) {{ if (hooks.onUiSetVisible) hooks.onUiSetVisible(String(id), Boolean(vis)); }},
          was_clicked: function (id) {{ return hooks.onUiWasClicked ? Boolean(hooks.onUiWasClicked(String(id))) : false; }}
        }},
        bus: {{
          on: function (topic, fn) {{ busListeners.push({{ topic: String(topic), fn: fn }}); }},
          emit: function (topic, payload) {{
            var p = payload || {{}};
            for (var i = 0; i < busListeners.length; i++) {{
              var l = busListeners[i];
              if (l.topic === topic || l.topic === "*") {{
                l.fn(p, makeCtx(0, "ctx.bus", 0));
              }}
            }}
            if (hooks.onBusEmit) hooks.onBusEmit(String(topic), p);
          }}
        }},
        camera: {{
          set_preset: function (idx) {{ if (hooks.onCameraPreset) hooks.onCameraPreset(Number(idx)); }},
          shake: function (amp, dur) {{ if (hooks.onCameraShake) hooks.onCameraShake(Number(amp), Number(dur)); }},
          set_virtual_pose: function (eid, eye, target, fov, roll) {{ if (hooks.onCameraSetVirtualPose) hooks.onCameraSetVirtualPose(Number(eid), eye, target, fov, roll); }},
          set_move_basis_yaw: function (yaw) {{ if (hooks.onCameraSetMoveBasisYaw) hooks.onCameraSetMoveBasisYaw(yaw); }}
        }},
        storage: {{
          get: function (key) {{ return hooks.onStorageGet ? hooks.onStorageGet(String(key)) : undefined; }},
          set: function (key, val) {{ if (hooks.onStorageSet) hooks.onStorageSet(String(key), val); }}
        }},
        input: {{
          is_key_down: function (k) {{ return hooks.isKeyDown ? Boolean(hooks.isKeyDown(String(k))) : false; }},
          was_key_just_pressed: function (k) {{ return hooks.wasKeyJustPressed ? Boolean(hooks.wasKeyJustPressed(String(k))) : false; }},
          is_cursor_locked: function () {{ return hooks.isCursorLocked ? Boolean(hooks.isCursorLocked()) : false; }},
          set_cursor_locked: function (locked) {{ if (hooks.onSetCursorLocked) hooks.onSetCursorLocked(Boolean(locked)); }}
        }},
        world: {{
          translate: function (eid, d) {{ if (hooks.onWorldTranslate) hooks.onWorldTranslate(Number(eid), d); }},
          set_rot: function (eid, r) {{ if (hooks.onWorldSetRot) hooks.onWorldSetRot(Number(eid), r); }},
          raycast: function (o, d, maxD, opts) {{ return hooks.onWorldRaycast ? hooks.onWorldRaycast(o, d, maxD, opts) : undefined; }},
          sphere_cast: function (o, d, maxD, r, opts) {{ return hooks.onWorldSphereCast ? hooks.onWorldSphereCast(o, d, maxD, r, opts) : undefined; }}
        }}
      }};
    }}

    return {{
      modules: Object.keys(MODULES),
      gameState: gameState,
      logs: logs,
      start: function (autoloads, entityScripts, sceneUri) {{
        var al = autoloads || [];
        for (var i = 0; i < al.length; i++) {{
          var m = loadModule(al[i]);
          autoloadStates[al[i]] = {{}};
          if (m && typeof m.on_ready === "function") m.on_ready(makeCtx(0, al[i], 0), autoloadStates[al[i]]);
          if (m && typeof m.on_scene_loaded === "function") m.on_scene_loaded(makeCtx(0, al[i], 0), autoloadStates[al[i]], sceneUri || "res://scenes/main.ron");
        }}
        var es = entityScripts || [];
        for (var j = 0; j < es.length; j++) {{
          var item = es[j];
          var em = loadModule(item.module);
          entityStates[item.id] = {{}};
          if (em && typeof em.on_ready === "function") em.on_ready(makeCtx(item.id, item.module, 0), entityStates[item.id]);
        }}
      }},
      step: function (dt, autoloads, entityScripts) {{
        simTime += dt;
        var al = autoloads || [];
        for (var i = 0; i < al.length; i++) {{
          var m = loadModule(al[i]);
          if (m && typeof m.on_physics_tick === "function") m.on_physics_tick(makeCtx(0, al[i], dt), autoloadStates[al[i]], dt);
          if (m && typeof m.on_frame === "function") m.on_frame(makeCtx(0, al[i], dt), autoloadStates[al[i]], dt);
          if (m && typeof m.on_late_frame === "function") m.on_late_frame(makeCtx(0, al[i], dt), autoloadStates[al[i]], dt);
        }}
        var es = entityScripts || [];
        for (var j = 0; j < es.length; j++) {{
          var item = es[j];
          var em = loadModule(item.module);
          if (em && typeof em.on_physics_tick === "function") em.on_physics_tick(makeCtx(item.id, item.module, dt), entityStates[item.id], dt);
          if (em && typeof em.on_frame === "function") em.on_frame(makeCtx(item.id, item.module, dt), entityStates[item.id], dt);
          if (em && typeof em.on_late_frame === "function") em.on_late_frame(makeCtx(item.id, item.module, dt), entityStates[item.id], dt);
        }}
      }},
      emitBus: function (topic, payload) {{
        makeCtx(0, "host", 0).bus.emit(topic, payload);
      }}
    }};
  }}

  root.__SPLAX_AOT_MODULES__ = MODULES;
  root.__SPLAX_CREATE_AOT_RUNTIME__ = createRuntime;
}})(typeof globalThis !== "undefined" ? globalThis : (typeof window !== "undefined" ? window : this));
"##,
        modules_body = entries.join(",\n")
    );

    Ok(AotJsBundle {
        js_source,
        module_names,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpile_starter_autoload_and_behavior_scripts_without_eval() {
        let mut mods = BTreeMap::new();
        mods.insert(
            "autoloads/game_manager".to_string(),
            r#"
            export type ScorePayload = { amount: number? }
            local GameManager = {}
            function GameManager.on_ready(ctx, self)
                ctx.game_state.score = ctx.game_state.score or 0
                ctx.bus.on("score.add", function(payload: ScorePayload, c)
                    c.game_state.score += (payload.amount or 10)
                    c.ui.set_text("score_label", "SCORE: " .. tostring(c.game_state.score))
                end)
            end
            return GameManager
            "#
            .to_string(),
        );
        mods.insert(
            "behaviors/player".to_string(),
            r#"
            local Player = {}
            function Player.on_ready(ctx, self)
                self.elapsed = 0
                local items = { 10, 20, label = "ok" }
                local sum: number = 0
                for i = 1, #items do
                    sum += items[i]
                end
                self.sum = if sum > 25 then sum else 0
            end
            function Player.on_physics_tick(ctx, self, dt: number)
                self.elapsed = (self.elapsed or 0) + dt
            end
            return Player
            "#
            .to_string(),
        );

        let bundle = transpile_project_scripts_to_static_js(&mods).unwrap();
        assert!(bundle.warnings.is_empty(), "warnings: {:?}", bundle.warnings);
        assert_eq!(bundle.module_names.len(), 2);
        // Hard CSP invariants: zero eval, zero new Function, zero with()
        assert!(!bundle.js_source.contains("eval("));
        assert!(!bundle.js_source.contains("new Function"));
        assert!(!bundle.js_source.contains("with ("));
        assert!(bundle.js_source.contains("\"autoloads/game_manager\""));
        assert!(bundle.js_source.contains("\"behaviors/player\""));
    }
}
