//! Muse Glimmer 1.5 (`muse-glimmer`): dense 30B transformer with SWA `[L,L,L,G]` attention, gated attention,
//! QK-norm, NORM RoPE on the local layers only, post-norms, logit scaling and tanh softcap.
//! Separate CPU/CUDA-matvec forward (mirrors llama.cpp `muse-glimmer.cpp`), ViT-G/14 perception encoder for images
//! (`muse-glimmer-1.5` projector) and the bundled DFlash2 drafter (`--draft-model`).
pub mod device;
pub mod dflash;
pub mod forward;

use crate::chat::{Json, Msg, IMAGE_MARK};
use crate::gguf::Gguf;
use crate::tokenizer::Tokenizer;
use anyhow::{Context, Result, bail, ensure};
use std::io::{BufRead, Write};
use std::path::Path;

pub const ARCH: &str = "muse-glimmer";

const BOS: &str = "<|begin_of_text|>";
const START: &str = "<|start|>";
const MESSAGE: &str = "<|message|>";
const EOM: &str = "<|eom|>";
const EOT: &str = "<|eot|>";
const IMAGE_START: &str = "<|image_start|>";
const IMAGE_END: &str = "<|image_end|>";
const PATCH: &str = "<|patch|>";

pub use crate::deepseek::chat::gpu_defaults;

fn escape(s: &str) -> String {
    s.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
}
fn escape_header(s: &str) -> String { escape(s).replace('\r', " ").replace('\n', " ") }
fn escape_attr(s: &str) -> String {
    escape_header(s).replace('&', "&amp;").replace('"', "&quot;").replace('\'', "&#39;").replace('<', "&lt;").replace('>', "&gt;")
}

/// Current UTC date as `YYYY-MM-DD` (the template's `strftime_now('%Y-%m-%d')`).
fn today() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()) as i64;
    let z = secs.div_euclid(86_400) + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    let y = y + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}")
}

fn render_content(content: &str, n_images: usize) -> String {
    let marks = content.matches(IMAGE_MARK).count();
    let mut s = String::new();
    if marks == 0 {
        if n_images > 0 { s.push_str(&PATCH.repeat(n_images)); }
        s.push_str(&escape(content));
        return s;
    }
    let parts: Vec<&str> = content.split(IMAGE_MARK).collect();
    for (i, part) in parts.iter().enumerate() {
        if i > 0 { s.push_str(PATCH); }
        // `Msg::from_json` joins typed content parts with newlines; llama.cpp does not add
        // newlines around media markers, so drop the separators directly touching one.
        let mut p = *part;
        if i > 0 { p = p.strip_prefix('\n').unwrap_or(p); }
        if i + 1 < parts.len() { p = p.strip_suffix('\n').unwrap_or(p); }
        s.push_str(&escape(p));
    }
    s
}

fn json_str(s: &str) -> String { Json::Str(s.to_string()).dump() }

fn fn_line(name: &str, f: &Json, deferred: bool) -> String {
    let desc = f.get("description").as_str().unwrap_or("");
    let p = f.get("parameters");
    if deferred {
        let desc = format!("{} [deferred: use tool_search to load full schema]", if desc.is_empty() { String::new() } else { format!("{desc} ") });
        return format!("\n{{\"name\": {}, \"description\": {}, \"defer_loading\": true}}", escape(&json_str(name)), escape(&json_str(&desc)));
    }
    let pj = match p {
        Json::Obj(o) => {
            let v = Json::Obj(o.clone());
            let has_ap = o.iter().any(|(k, _)| k == "additionalProperties");
            if o.is_empty() {
                "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string()
            } else if !has_ap {
                let mut s = v.dump();
                s.pop();
                format!("{s}, \"additionalProperties\": false}}")
            } else {
                v.dump()
            }
        }
        Json::Null => "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string(),
        other => other.dump(),
    };
    format!("\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}", escape(&json_str(name)), escape(&json_str(desc)), escape(&pj))
}

fn render_tool_defs(tools: &[Json]) -> String {
    let mut s = String::new();
    s.push_str("In this environment you have access to a set of tools you can use to answer the user's question.\n\n");
    s.push_str("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n");
    s.push_str("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n");
    s.push_str("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n");
    s.push_str("Here are the functions available in JSONSchema format:\n");
    let (mut meta, mut fns) = (String::new(), String::new());
    let mut loose = false;
    for tool in tools {
        if tool.get("type").as_str() == Some("namespace") {
            let ns_deferred = matches!(tool.get("defer_loading"), Json::Bool(true));
            let ns_desc = tool.get("description").as_str().unwrap_or("");
            let members: &[Json] = match tool.get("tools") { Json::Arr(a) => a.as_slice(), _ => &[] };
            let (mut t, mut f) = (false, false);
            for m in members {
                let mfn = if matches!(m.get("function"), Json::Obj(_)) { m.get("function") } else { m };
                match mfn.get("defer_loading") {
                    Json::Bool(false) => f = true,
                    _ => t = true,
                }
            }
            let ns_desc = if ns_deferred {
                format!("{}[deferred: use tool_search to discover functions]", if ns_desc.is_empty() { String::new() } else { format!("{ns_desc} ") })
            } else { ns_desc.to_string() };
            if ns_deferred {
                meta += &format!("\n{{\"name\": {}, \"description\": {}, \"has_deferred_functions\": true}}", escape(&json_str(tool.get("name").as_str().unwrap_or(""))), escape(&json_str(&ns_desc)));
            } else {
                meta += &format!("\n{{\"name\": {}, \"description\": {}}}", escape(&json_str(tool.get("name").as_str().unwrap_or(""))), escape(&json_str(&ns_desc)));
            }
            for m in members {
                let mfn = if matches!(m.get("function"), Json::Obj(_)) { m.get("function") } else { m };
                let d = mfn.get("defer_loading");
                let eager = t && f && matches!(d, Json::Bool(false));
                if !ns_deferred || eager {
                    let name = format!("{}.{}", tool.get("name").as_str().unwrap_or(""), mfn.get("name").as_str().unwrap_or(""));
                    let deferred = if ns_deferred { !eager } else { matches!(d, Json::Bool(true)) };
                    fns += &fn_line(&name, mfn, deferred);
                }
            }
        } else {
            let f = if matches!(tool.get("function"), Json::Obj(_)) { tool.get("function") } else { tool };
            if !loose {
                meta += "\n{\"name\": \"\", \"description\": \"\"}";
                loose = true;
            }
            fns += &fn_line(f.get("name").as_str().unwrap_or(""), f, matches!(f.get("defer_loading"), Json::Bool(true)));
        }
    }
    s.push_str("// Tool metadata");
    s.push_str(&meta);
    s.push_str("\n// Function schemas");
    s.push_str(&fns);
    s.push_str("\n\n");
    s.push_str("Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n");
    s.push_str("(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n");
    s.push_str("to=example_tool_name_1.example_function_name_1\n\n");
    s.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n");
    s.push_str("<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n");
    s.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    s.push_str("to=example_tool_name_2.example_function_name_2\n\n");
    s.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n");
    s.push_str("<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines</atem:parameter>\n");
    s.push_str("<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n");
    s.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    s.push_str("Tool Use Constraints:\n");
    s.push_str("You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    s
}

fn render_valid_recipients(tools: &[Json]) -> String {
    let mut s = String::from("Use the appropriate recipient for each message:\n\n");
    s.push_str("- \"self\": private reasoning and tool planning.\n");
    s.push_str("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    let mut recipients = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    if !tools.is_empty() {
        let mut names: Vec<String> = Vec::new();
        let mut first = false;
        for tool in tools {
            if tool.get("type").as_str() == Some("namespace") {
                names.push(format!("{}.*", tool.get("name").as_str().unwrap_or("")));
            } else if !first {
                let f = if matches!(tool.get("function"), Json::Obj(_)) { tool.get("function") } else { tool };
                let name = f.get("name").as_str().unwrap_or("");
                first = true;
                names.push(format!("[func_name] (e.g., {name})"));
            }
        }
        names.sort();
        names.dedup();
        for n in &names { recipients.push(format!("\"{}\"", escape_header(n))); }
        s.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    recipients.push("\"user\"".into());
    s.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
    s.push_str(&format!("\n# Valid recipients: {}.", recipients.join(", ")));
    s
}

fn render_atem(name: &str, args: &Json) -> String {
    let mut s = format!("<atem:function_calls>\n<atem:invoke name=\"{}\">\n", escape_attr(name));
    if let Json::Obj(o) = args {
        for (k, v) in o {
            s += &format!("<atem:parameter name=\"{}\">", escape_attr(k));
            match v {
                Json::Bool(b) => s.push_str(if *b { "true" } else { "false" }),
                Json::Null => s.push_str("null"),
                Json::Arr(_) | Json::Obj(_) => s.push_str(&escape(&v.dump())),
                Json::Str(x) => s.push_str(&escape(x)),
                Json::Num(_) => s.push_str(&escape(&v.dump())),
            }
            s += "</atem:parameter>\n";
        }
    }
    s += "</atem:invoke>\n</atem:function_calls>";
    s
}

fn effort_value(effort: &str) -> Result<(&'static str, u32)> {
    Ok(match effort {
        "low" => ("low", 8),
        "medium" => ("medium", 32),
        "high" => ("high", 256),
        "xhigh" | "max" => ("xhigh", 512),
        other => bail!("Unsupported reasoning_effort: {other}. Expected one of: low, medium, high, xhigh."),
    })
}

/// Render the GGUF's Muse Glimmer chat template (no generation-only `think` toggling beyond the effort level).
pub fn render(msgs: &[Msg], tools: &[Json], effort: &str) -> String {
    let (_, effort_n) = effort_value(effort).unwrap_or(("xhigh", 512));
    let mut s = String::from(BOS);
    let first_sys = msgs.first().is_some_and(|m| m.role == "system" || m.role == "developer");
    let instructions = if first_sys {
        let c = render_content(&msgs[0].content, msgs[0].images.len());
        c.replace("Reasoning effort", "Reasoning strength")
            .replace("Reasoning Effort", "Reasoning Strength")
            .replace("reasoning effort", "reasoning strength")
            .replace("REASONING EFFORT", "REASONING STRENGTH")
    } else { String::new() };
    let rest = if first_sys { &msgs[1..] } else { msgs };
    let mut parts = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs".to_string(),
        "Knowledge cutoff: 2026-02-28.".to_string(),
        format!("Current date: {}.", today()),
    ];
    if !instructions.is_empty() { parts.push(instructions.clone()); }
    if !tools.is_empty() { parts.push(render_tool_defs(tools).trim().to_string()); }
    if !instructions.to_lowercase().contains("reasoning strength:") {
        parts.push(format!("Reasoning strength: {effort_n}."));
    }
    parts.push(render_valid_recipients(tools));
    s += START; s += "system"; s += MESSAGE;
    s += &parts.join("\n\n");
    s += EOT;

    let mut tool_names: std::collections::VecDeque<String> = Default::default();
    for (i, m) in rest.iter().enumerate() {
        let next_same = rest.get(i + 1).is_some_and(|n| n.role == m.role);
        let end_token = if next_same { EOM } else { EOT };
        match m.role.as_str() {
            "system" | "developer" => {
                s += START; s += &m.role; s += MESSAGE;
                s += &render_content(&m.content, m.images.len());
                s += EOT;
            }
            "user" => {
                s += START; s += "user"; s += MESSAGE;
                s += &render_content(&m.content, m.images.len());
                s += EOT;
            }
            "tool" => {
                let name = tool_names.pop_front().unwrap_or_else(|| "tool".into());
                s += START; s += "tool "; s += &escape_header(&name); s += MESSAGE;
                s += &format!("<tool_output name=\"{}\">\n", escape_attr(&name));
                s += &render_content(&m.content, m.images.len());
                s += "\n</tool_output>"; s += EOT;
            }
            "assistant" => {
                let reasoning = m.reasoning.as_deref().unwrap_or("");
                let body = render_content(&m.content, m.images.len());
                if !reasoning.is_empty() {
                    s += START; s += "assistant to=self"; s += MESSAGE;
                    s += &escape(reasoning); s += EOM;
                }
                if !m.calls.is_empty() {
                    if !body.is_empty() {
                        s += START; s += "assistant to=commentary"; s += MESSAGE;
                        s += &body; s += EOM;
                    }
                    for (ci, c) in m.calls.iter().enumerate() {
                        s += START; s += "assistant to="; s += &escape_header(&c.name); s += MESSAGE;
                        s += &render_atem(&c.name, &c.args);
                        s += if ci + 1 == m.calls.len() { end_token } else { EOM };
                        tool_names.push_back(c.name.clone());
                    }
                } else if !body.is_empty() || reasoning.is_empty() {
                    s += START; s += "assistant to=user"; s += MESSAGE;
                    s += &body; s += EOT;
                }
            }
            _ => {}
        }
    }
    s += START; s += "assistant";
    s
}

/// Reasoning effort for a request/CLI flag. Muse's levels are low/medium/high/xhigh; `none` maps to low.
pub fn effort_for(think: Option<bool>, requested: Option<&str>) -> &'static str {
    let e = requested.map(str::trim).filter(|s| !s.is_empty());
    match e {
        Some("low") | Some("minimal") | Some("none") | Some("off") => "low",
        Some("medium") => "medium",
        Some("high") => "high",
        Some("xhigh") | Some("max") => "xhigh",
        Some(other) => other.parse::<f32>().map_or("xhigh", |n| if n < 0.2 { "low" } else if n < 0.5 { "medium" } else if n < 0.8 { "high" } else { "xhigh" }),
        None => match think {
            Some(false) => "low",
            _ => "xhigh",
        },
    }
}

/// Expand `<|patch|>` image markers into `<|image_start|>`, projector rows and `<|image_end|>`, prepending BOS when absent.
pub fn prompt_seq<'a>(
    tok: &Tokenizer,
    text: &str,
    images: Option<(&[(usize, usize)], &'a [Vec<Vec<f32>>])>,
) -> Result<Vec<(u32, Option<&'a [f32]>)>> {
    let (grids, embs) = images.unwrap_or((&[], &[]));
    let parts: Vec<&str> = text.split(PATCH).collect();
    let n_mark = parts.len().saturating_sub(1);
    if n_mark == 0 && !grids.is_empty() {
        // No marker in the text: images go in front.
        let text2 = format!("{}{}", PATCH.repeat(grids.len()), text);
        return prompt_seq(tok, &text2, Some((grids, embs)));
    }
    ensure!(n_mark == grids.len(), "prompt has {n_mark} image placeholder(s) for {} image(s)", grids.len());
    ensure!(embs.len() == grids.len(), "image count mismatch");
    let img_start = tok.token_id(IMAGE_START).context("tokenizer has no <image_start|>")?;
    let img_end = tok.token_id(IMAGE_END).context("tokenizer has no <image_end|>")?;
    let soft = tok.token_id(PATCH).or_else(|| tok.token_id(IMAGE_START)).context("tokenizer has no <patch>")?;
    let mut seq: Vec<(u32, Option<&'a [f32]>)> = Vec::new();
    for (i, part) in parts.iter().enumerate() {
        if i > 0 {
            seq.push((img_start, None));
            let (nx, ny) = grids[i - 1];
            let rows = &embs[i - 1];
            ensure!(rows.len() == nx * ny, "image {}: {} rows for {nx}x{ny} tokens", i - 1, rows.len());
            for r in rows { seq.push((soft, Some(r.as_slice()))); }
            seq.push((img_end, None));
        }
        if !part.is_empty() {
            for id in tok.encode(part)? { seq.push((id, None)); }
        }
    }
    let bos = tok.token_id(BOS).unwrap_or(200000);
    if seq.first().map(|x| x.0) != Some(bos) { seq.insert(0, (bos, None)); }
    Ok(seq)
}

/// Token count of the prompt `prompt_seq` would build, without allocating projector-row buffers.
pub fn count_prompt_tokens(tok: &Tokenizer, text: &str, grids: &[(usize, usize)]) -> Result<usize> {
    let parts: Vec<&str> = text.split(PATCH).collect();
    let n_mark = parts.len().saturating_sub(1);
    if n_mark == 0 && !grids.is_empty() {
        return count_prompt_tokens(tok, &format!("{}{}", PATCH.repeat(grids.len()), text), grids);
    }
    ensure!(n_mark == grids.len(), "prompt has {n_mark} image placeholder(s) for {} image(s)", grids.len());
    let img_start = tok.token_id(IMAGE_START).context("tokenizer has no <image_start|>")?;
    let img_end = tok.token_id(IMAGE_END).context("tokenizer has no <image_end|>")?;
    let soft = tok.token_id(PATCH).unwrap_or(img_start);
    let bos = tok.token_id(BOS).unwrap_or(200000);
    let mut ids: Vec<u32> = Vec::new();
    for (i, part) in parts.iter().enumerate() {
        if i > 0 {
            ids.push(img_start);
            let (nx, ny) = grids[i - 1];
            ensure!(nx > 0 && ny > 0, "image {} has an empty grid", i - 1);
            ids.extend(std::iter::repeat_n(soft, nx * ny));
            ids.push(img_end);
        }
        if !part.is_empty() { ids.extend(tok.encode(part)?); }
    }
    if ids.first() != Some(&bos) { ids.insert(0, bos); }
    Ok(ids.len())
}

fn raw_prompt_with_images(prompt: &str, n_images: usize) -> String {
    if n_images == 0 { return prompt.to_string(); }
    if prompt.contains(PATCH) { return prompt.to_string(); }
    if prompt.contains(IMAGE_MARK) { return prompt.replace(IMAGE_MARK, PATCH); }
    if prompt.contains("<image>") { return prompt.replace("<image>", PATCH); }
    format!("{}{}", PATCH.repeat(n_images), prompt)
}

// ---------------------------------------------------------------------------------------------------------------
// Reply parsing
// ---------------------------------------------------------------------------------------------------------------

#[derive(Debug, Default, Clone)]
pub struct ParsedReply {
    pub reasoning: String,
    pub content: String,
    pub calls: Vec<(String, Json)>,
}

fn unescape_xml(s: &str) -> String {
    s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&#39;", "'").replace("&amp;", "&")
}

/// Return true if `tools` declares `param_name` of `fn_name` as a string (not an object/array/scalar), so a
/// string value that happens to be valid JSON (e.g. writing `tauri.conf.json`) stays a `Json::Str`.
fn param_expects_string(tools: &[Json], fn_name: &str, param_name: &str, raw_val: &str) -> bool {
    let check_fn = |f: &Json| -> Option<bool> {
        let prop = f.get("parameters").get("properties").get(param_name);
        if matches!(prop, Json::Null) { return None; }
        match prop.get("type") {
            Json::Str(s) => Some(s == "string"),
            Json::Arr(a) => {
                let has_str = a.iter().any(|x| x.as_str() == Some("string"));
                let has_null = a.iter().any(|x| x.as_str() == Some("null"));
                let has_other = a.iter().any(|x| matches!(x.as_str(), Some("object" | "array" | "number" | "integer" | "boolean")));
                if has_str && !has_other {
                    Some(!(has_null && raw_val.trim() == "null"))
                } else {
                    Some(false)
                }
            }
            _ => None,
        }
    };
    for tool in tools {
        if tool.get("type").as_str() == Some("namespace") {
            let ns = tool.get("name").as_str().unwrap_or("");
            if let Json::Arr(members) = tool.get("tools") {
                for m in members {
                    let mfn = if matches!(m.get("function"), Json::Obj(_)) { m.get("function") } else { m };
                    let mname = mfn.get("name").as_str().unwrap_or("");
                    if fn_name == mname || fn_name == format!("{ns}.{mname}") {
                        return check_fn(mfn).unwrap_or(false);
                    }
                }
            }
        } else {
            let f = if matches!(tool.get("function"), Json::Obj(_)) { tool.get("function") } else { tool };
            if f.get("name").as_str() == Some(fn_name) {
                return check_fn(f).unwrap_or(false);
            }
        }
    }
    false
}

fn parse_atem_calls(body: &str, fallback: &str, tools: &[Json]) -> Vec<(String, Json)> {
    let mut calls = Vec::new();
    let mut rest = body;
    while let Some(p) = rest.find("<atem:invoke") {
        let after = &rest[p + "<atem:invoke".len()..];
        let Some(eq) = after.find("name=\"") else { rest = after; continue };
        let name_start = eq + 6;
        let Some(endq) = after[name_start..].find('"') else { break };
        let mut name = unescape_xml(&after[name_start..name_start + endq]);
        if name.is_empty() { name = fallback.to_string(); }
        let Some(gt) = after[name_start + endq..].find('>') else { break };
        let body_start = name_start + endq + gt + 1;
        let (inner, after_invoke) = match after[body_start..].find("</atem:invoke>") {
            Some(e) => (&after[body_start..body_start + e], &after[body_start + e + "</atem:invoke>".len()..]),
            None => (&after[body_start..], ""),
        };
        let mut args: Vec<(String, Json)> = Vec::new();
        let mut r = inner;
        while let Some(pp) = r.find("<atem:parameter") {
            let a = &r[pp + "<atem:parameter".len()..];
            let Some(peq) = a.find("name=\"") else { r = a; continue };
            let ns = peq + 6;
            let Some(neq) = a[ns..].find('"') else { break };
            let key = unescape_xml(&a[ns..ns + neq]);
            let Some(pgt) = a[ns + neq..].find('>') else { break };
            let vstart = ns + neq + pgt + 1;
            let (val, next) = match a[vstart..].find("</atem:parameter>") {
                Some(e) => (&a[vstart..vstart + e], &a[vstart + e + "</atem:parameter>".len()..]),
                None => (&a[vstart..], ""),
            };
            let jv = if param_expects_string(tools, &name, &key, val) {
                Json::Str(val.to_string())
            } else {
                match serde_json::from_str::<serde_json::Value>(val) {
                    Ok(serde_json::Value::String(s)) => Json::Str(s),
                    Ok(v) => serde_json::from_str::<Json>(&v.to_string()).unwrap_or_else(|_| Json::Str(val.to_string())),
                    Err(_) => Json::Str(val.to_string()),
                }
            };
            args.push((key, jv));
            r = next;
        }
        calls.push((name, Json::Obj(args)));
        rest = after_invoke;
    }
    calls
}

/// Parse a Muse Glimmer ATEM reply (`to=self` reasoning, `to=user`/`to=commentary` content, `to=<tool>` tool calls).
pub fn parse_reply(text: &str, tools_allowed: bool) -> ParsedReply {
    parse_reply_with_tools(text, tools_allowed, &[])
}

pub fn parse_reply_with_tools(text: &str, tools_allowed: bool, tools: &[Json]) -> ParsedReply {
    let mut out = ParsedReply::default();
    let mut i = 0usize;
    while i < text.len() {
        let Some(rel) = text[i..].find(MESSAGE) else { break };
        let mpos = i + rel;
        let header = &text[i..mpos];
        let recip = if let Some(rp) = header.rfind(" to=") {
            &header[rp + 4..]
        } else if let Some(rest) = header.trim_start().strip_prefix("to=") {
            // The first header can start with to= and no leading space.
            rest
        } else {
            // A header with no recipient (bare <|start|>assistant or assistant) is a final reply to the user,
            // as in llama.cpp where " to=user" is optional.
            let h = header.trim();
            let h = h.strip_prefix(START).map_or(h, str::trim);
            if !(h.is_empty() || h == "assistant") { i = mpos + MESSAGE.len(); continue }
            // Only the last segment of a turn is the final reply; an earlier bare segment is reasoning.
            if text[mpos + MESSAGE.len()..].contains(MESSAGE) { "self" } else { "user" }
        };
        let recip_raw = recip.trim();
        // Tolerate a stray retained <start|assistant prefix before the recipient.
        let recip = recip_raw.rsplit_once(START).map_or(recip_raw, |x| x.1);
        let recip = recip.strip_prefix("assistant").map_or(recip, str::trim);
        let recip = recip.trim();
        let start = mpos + MESSAGE.len();
        let mut end = text.len();
        let mut next_i = text.len();
        for (tag, _) in [(EOM, 0), (EOT, 0), (START, 0)] {
            if let Some(p) = text[start..].find(tag) {
                let abs = start + p;
                if abs < end { end = abs; next_i = abs + tag.len(); }
            }
        }
        let body = &text[start..end];
        match recip {
            "self" => out.reasoning.push_str(body),
            "user" | "commentary" => out.content.push_str(body),
            other => {
                let calls = parse_atem_calls(body, other, tools);
                if !calls.is_empty() {
                    if tools_allowed { out.calls.extend(calls); }
                    else { out.content.push_str(body); }
                } else if !body.is_empty() {
                    out.content.push_str(body);
                }
            }
        }
        i = next_i;
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamKind {
    Think,
    Content,
}

#[derive(Debug, Clone)]
enum StreamRole {
    Think,
    Content,
    Bare,
    Tool(String),
}

#[derive(Debug, Clone)]
enum StreamState {
    Header,
    Body(StreamRole),
}

/// Incremental ATEM reply splitter for live SSE streaming (`to=self` -> `reasoning_content`,
/// `to=user`/`to=commentary` -> `content`, `to=<tool>` -> buffered `tool_calls`).
struct StreamSplitter<'a> {
    state: StreamState,
    buf: String,
    bare_buf: String,
    tool_buf: String,
    tools_allowed: bool,
    tools: &'a [Json],
    stops: &'a [String],
    calls: Vec<(String, Json)>,
    stop_hit: bool,
}

impl<'a> StreamSplitter<'a> {
    fn new(tools_allowed: bool, tools: &'a [Json], stops: &'a [String]) -> Self {
        Self {
            state: StreamState::Header,
            buf: String::new(),
            bare_buf: String::new(),
            tool_buf: String::new(),
            tools_allowed,
            tools,
            stops,
            calls: Vec::new(),
            stop_hit: false,
        }
    }

    fn holdback(&self) -> usize {
        let mut max_h = 0usize;
        for tag in [EOM, EOT, START].into_iter().chain(self.stops.iter().map(String::as_str)) {
            if tag.len() <= 1 { continue; }
            let cap = (tag.len() - 1).min(self.buf.len());
            for k in (max_h + 1..=cap).rev() {
                if tag.is_char_boundary(k) && self.buf.ends_with(&tag[..k]) {
                    max_h = k;
                    break;
                }
            }
        }
        max_h
    }

    fn flush_tool(&mut self, name: &str, on_emit: &mut impl FnMut(StreamKind, &str) -> bool) -> bool {
        let body = std::mem::take(&mut self.tool_buf);
        let parsed = parse_atem_calls(&body, name, self.tools);
        if !parsed.is_empty() {
            if self.tools_allowed {
                self.calls.extend(parsed);
                true
            } else {
                on_emit(StreamKind::Content, &body)
            }
        } else if !body.is_empty() {
            on_emit(StreamKind::Content, &body)
        } else {
            true
        }
    }

    fn push(&mut self, piece: &str, mut on_emit: impl FnMut(StreamKind, &str) -> bool) -> bool {
        self.buf.push_str(piece);
        loop {
            match self.state.clone() {
                StreamState::Header => {
                    let Some(mpos) = self.buf.find(MESSAGE) else { break };
                    let role = {
                        let header = &self.buf[..mpos];
                        let explicit = if let Some(rp) = header.rfind(" to=") {
                            Some(&header[rp + 4..])
                        } else {
                            header.trim_start().strip_prefix("to=")
                        };
                        if let Some(recip) = explicit {
                            let recip_raw = recip.trim();
                            let recip = recip_raw.rsplit_once(START).map_or(recip_raw, |x| x.1);
                            let recip = recip.strip_prefix("assistant").map_or(recip, str::trim).trim();
                            match recip {
                                "self" => Some(StreamRole::Think),
                                "user" | "commentary" => Some(StreamRole::Content),
                                other => Some(StreamRole::Tool(other.to_string())),
                            }
                        } else {
                            let h = header.trim();
                            let h = h.strip_prefix(START).map_or(h, str::trim);
                            if h.is_empty() || h == "assistant" {
                                Some(StreamRole::Bare)
                            } else {
                                None
                            }
                        }
                    };
                    self.buf.drain(..mpos + MESSAGE.len());
                    if let Some(r) = role {
                        self.state = StreamState::Body(r);
                    }
                }
                StreamState::Body(role) => {
                    // Find earliest segment terminator or user stop string.
                    let mut best_tag: Option<(usize, usize, bool)> = None; // (pos, len, is_eot)
                    for tag in [EOM, EOT, START] {
                        if let Some(p) = self.buf.find(tag)
                            && best_tag.is_none_or(|(bp, _, _)| p < bp)
                        {
                            best_tag = Some((p, tag.len(), tag == EOT));
                        }
                    }
                    let mut best_stop: Option<usize> = None;
                    for s in self.stops {
                        if !s.is_empty()
                            && let Some(p) = self.buf.find(s.as_str())
                            && best_stop.is_none_or(|bp| p < bp)
                        {
                            best_stop = Some(p);
                        }
                    }
                    if let Some(sp) = best_stop && best_tag.is_none_or(|(tp, _, _)| sp <= tp) {
                        let seg: String = self.buf.drain(..sp).collect();
                        self.buf.clear();
                        self.stop_hit = true;
                        if !seg.is_empty() {
                            match &role {
                                StreamRole::Think => { let _ = on_emit(StreamKind::Think, &seg); }
                                StreamRole::Content => { let _ = on_emit(StreamKind::Content, &seg); }
                                StreamRole::Bare => { self.bare_buf.push_str(&seg); }
                                StreamRole::Tool(_) => { self.tool_buf.push_str(&seg); }
                            }
                        }
                        if matches!(role, StreamRole::Bare) && !self.bare_buf.is_empty() {
                            let b = std::mem::take(&mut self.bare_buf);
                            let _ = on_emit(StreamKind::Content, &b);
                        } else if let StreamRole::Tool(name) = &role {
                            let _ = self.flush_tool(name, &mut on_emit);
                        }
                        self.state = StreamState::Header;
                        return false;
                    }
                    if let Some((tp, tlen, is_eot)) = best_tag {
                        let seg: String = self.buf.drain(..tp).collect();
                        self.buf.drain(..tlen);
                        let ok = match &role {
                            StreamRole::Think => seg.is_empty() || on_emit(StreamKind::Think, &seg),
                            StreamRole::Content => seg.is_empty() || on_emit(StreamKind::Content, &seg),
                            StreamRole::Bare => {
                                self.bare_buf.push_str(&seg);
                                let b = std::mem::take(&mut self.bare_buf);
                                if b.is_empty() {
                                    true
                                } else {
                                    let k = if is_eot { StreamKind::Content } else { StreamKind::Think };
                                    on_emit(k, &b)
                                }
                            }
                            StreamRole::Tool(name) => {
                                self.tool_buf.push_str(&seg);
                                self.flush_tool(name, &mut on_emit)
                            }
                        };
                        self.state = StreamState::Header;
                        if !ok { return false; }
                        continue;
                    }
                    let hold = self.holdback();
                    let emit_len = self.buf.len().saturating_sub(hold);
                    if emit_len > 0 {
                        let seg: String = self.buf.drain(..emit_len).collect();
                        let ok = match &role {
                            StreamRole::Think => on_emit(StreamKind::Think, &seg),
                            StreamRole::Content => on_emit(StreamKind::Content, &seg),
                            StreamRole::Bare => { self.bare_buf.push_str(&seg); true }
                            StreamRole::Tool(_) => { self.tool_buf.push_str(&seg); true }
                        };
                        if !ok { return false; }
                    }
                    break;
                }
            }
        }
        true
    }

    fn finish(&mut self, mut on_emit: impl FnMut(StreamKind, &str) -> bool) {
        if let StreamState::Body(role) = self.state.clone() {
            let tail = std::mem::take(&mut self.buf);
            match role {
                StreamRole::Think => { if !tail.is_empty() { let _ = on_emit(StreamKind::Think, &tail); } }
                StreamRole::Content => { if !tail.is_empty() { let _ = on_emit(StreamKind::Content, &tail); } }
                StreamRole::Bare => {
                    self.bare_buf.push_str(&tail);
                    let b = std::mem::take(&mut self.bare_buf);
                    if !b.is_empty() { let _ = on_emit(StreamKind::Content, &b); }
                }
                StreamRole::Tool(name) => {
                    self.tool_buf.push_str(&tail);
                    let _ = self.flush_tool(&name, &mut on_emit);
                }
            }
        }
        self.state = StreamState::Header;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Decoding
// ---------------------------------------------------------------------------------------------------------------

// Count the anchor in the block size. Stay >= 4 so verify always hits the RDNA2 gemv_q_m8 kernel (nt >= 3),
// grow on a full match, step down on low acceptance, and briefly pause on a total miss at block 4.
fn next_block(block: usize, accepted: usize, max: usize) -> (usize, usize) {
    let min_b = 4.min(max);
    if accepted + 1 == block {
        ((block * 2).min(max), 0)
    } else if block <= min_b && accepted == 0 {
        (min_b, 2)
    } else if accepted < block / 2 {
        ((block / 2).max(min_b), 0)
    } else {
        (block, 0)
    }
}

// Measured step cost T_step(B) on the RX 6750 XT (ms), from STRATA_MUSE_DEBUG timings after commit 17a11c62
// (gemv_q_m8 RPW=2 at TPL=8, fused wq+wgate, dp4a accumulators) + Q3_K DFlash-2: commit + draft_block(B - 1) +
// verify(B). verify uses gemv_q_m8's TPL = 2 / 4 / 8 for nt <= 4 / 8 / 16: B=4 65.1 ms, B=8 92.6 ms, B=16 155.2 ms.
// B = 2 is an outlier (nt = 2 falls back to gemv_q) and is never chosen; B = 1 is the plain single-token step (33.8 ms).
const DFLASH_STEP_MS: &[(usize, f32)] = &[(1, 33.8), (4, 65.1), (8, 92.6), (16, 155.2)];

/// Expected tokens emitted by one speculative step of block size `b` when each drafted token is accepted
/// independently with probability `p`: 1 + p + ... + p^(b - 1).
fn expected_tokens(p: f64, b: usize) -> f64 {
    if b <= 1 { 1.0 } else if p >= 1.0 { b as f64 } else { (1.0 - p.powi(b as i32)) / (1.0 - p) }
}

/// Block size that maximizes expected tokens per second, E[tokens(p, b)] / T_step(b), over the measured cost
/// points, with hysteresis on the current choice so small sampling noise does not switch every step.
///
/// The geometric model understates multi-token blocks: real draft acceptance is bursty (runs of matching tokens are
/// more frequent than p^k predicts), so the served prompts delivered ~2.1 tokens/step at B = 4 where the geometric
/// model with the same p-hat predicts 1.86. A 1.10 burst factor on the speculative blocks keeps B = 4 chosen down
/// to p-hat ~0.44 and only drops to the plain single-token step when acceptance is truly low.
const BURST: f64 = 1.10;
fn pick_block(p: f64, cur: usize, max: usize, step_ms: &[(usize, f32)]) -> usize {
    let mut best = 1usize;
    let mut best_r = 0.0f64;
    for &(b, ms) in step_ms {
        if b > 1 && b > max { continue; }
        let mut r = expected_tokens(p, b) / (ms as f64 / 1000.0);
        if b > 1 { r *= BURST; }
        if b == cur { r *= 1.05; }
        if r > best_r { best_r = r; best = b; }
    }
    best
}

/// Exponentially decayed MLE of the per-draft acceptance probability from censored geometric trials: a trial of k
/// drafted tokens with `accepted` matching tokens contributes `accepted` successes, plus one failure when not all k
/// matched (the first mismatching position). The likelihood of that trial is p^accepted (1 - p)^failed, so the
/// block-size-independent MLE is A / (A + R) — full matches are censored trials and count as k successes only.
fn update_accept_mle(ema_a: f64, ema_r: f64, accepted: usize, drafted: usize, decay: f64) -> (f64, f64) {
    let failed = if accepted >= drafted { 0.0 } else { 1.0 };
    (decay * ema_a + accepted as f64, decay * ema_r + failed)
}

/// Laplace-smoothed acceptance probability (prior 0.5) from the decayed MLE counts.
fn accept_p(ema_a: f64, ema_r: f64) -> f64 { (ema_a + 1.0) / (ema_a + ema_r + 2.0) }

fn decode_tokens(
    m: &mut forward::MuseModel,
    mut df: Option<&mut dflash::MuseDFlash>,
    tok: &Tokenizer,
    lim: &mut Option<crate::grammar::Constraint>,
    mut logits: Vec<f32>,
    n: usize,
    drafts: &mut (usize, usize),
    mut piece: impl FnMut(&str) -> bool,
) -> (Vec<u32>, bool) {
    let eos = tok.eos_ids();
    let spec_on = lim.is_none() && std::env::var("STRATA_MUSE_SPEC").ok().as_deref() != Some("0");
    if lim.is_some() { df = None; }
    let fixed = std::env::var("STRATA_DFLASH_BLOCK").ok().and_then(|v| v.parse::<usize>().ok());
    let max_block = df.as_ref().map_or(2, |d| d.block_size.max(2));
    let start_block = std::env::var("STRATA_MUSE_BLOCK").ok().and_then(|v| v.parse::<usize>().ok());
    let mut block = fixed.or(start_block).unwrap_or(4).clamp(2, max_block);
    // Adaptive block size (STRATA_MUSE_ADAPT=0 keeps the old doubling/halving heuristic): an EWMA of the tokens
    // emitted per speculative step is inverted to the per-draft acceptance probability p, and the block size that
    // maximizes E[tokens(p, b)] / T_step(b) over the measured cost curve is chosen. B = 1 means no drafting at all
    // (the warm single-token step), used when acceptance is too low for speculation to pay off.
    let adapt = std::env::var("STRATA_MUSE_ADAPT").ok().as_deref() != Some("0");
    let (mut ema_a, mut ema_r) = (1.0f64, 1.0f64);  // decayed MLE counts, Laplace prior p = 0.5
    let mut probe_in = 0usize;                       // tokens until the next probe out of B = 1
    let mut pause = 0;
    let suffix_on = spec_on && std::env::var("STRATA_MUSE_SUFFIX").ok().as_deref() != Some("0");
    let mut suf_cool = 0usize;
    let mut suf_misses = 0u32;
    let has_drafter = df.is_some() && spec_on;
    if !has_drafter { m.drop_pending_feats(); }
    let (mut out, mut shown) = (Vec::new(), 0usize);
    let mut emit = |out: &[u32], shown: &mut usize| -> bool {
        let s = tok.decode(out).unwrap_or_default();
        if !s.ends_with('\u{FFFD}') && s.len() > *shown && s.is_char_boundary(*shown) {
            if !piece(&s[*shown..]) { return false; }
            *shown = s.len();
        }
        true
    };
    let fast_gpu = lim.is_none() && m.device().is_some();
    let mut next_id = if fast_gpu { crate::grammar::greedy(&mut None, &mut logits) } else { 0 };
    while out.len() < n {
        let next = if fast_gpu { next_id } else { crate::grammar::greedy(lim, &mut logits) };
        if eos.contains(&next) { return (out, true); }
        out.push(next);
        if !emit(&out, &mut shown) { break; }
        if out.len() >= n { break; }
        let rem = n - out.len();
        // Zero-cost CPU suffix drafter fast-path: only fires on high-confidence matches (order >= 8 with DFlash,
        // order >= 6 without) with draft length scaled to match order so short boilerplate never triggers wasted
        // verify(16) steps on unseen code.
        if suffix_on && suf_cool == 0 && rem >= 3 {
            let min_order = if has_drafter { 8 } else { 6 };
            let (mut suf, order) = crate::ngram::suffix_draft_with_order(&m.toks, next, rem.min(device::VERIFY_MAX - 1), &eos);
            if order >= min_order {
                let order_cap = if order >= 12 { 15 } else if order >= 8 { 7 } else { 3 };
                suf.truncate(order_cap.min(rem));
            } else {
                suf.clear();
            }
            if suf.len() >= 3 {
                if let Some(dflash) = df.as_deref_mut() && has_drafter {
                    let near_full = m.device().is_some_and(|d| d.pending_capture_rows() + 1 + suf.len() >= d.cap_capacity());
                    if near_full {
                        let feats = m.take_pending_feats();
                        dflash.commit_ctx(&feats, m.device());
                    }
                }
                let dbg = std::env::var_os("STRATA_MUSE_DEBUG").is_some();
                let t0 = std::time::Instant::now();
                let accepted = if fast_gpu {
                    let (acc, nid) = m.verify_greedy_ids(next, &suf, &eos);
                    next_id = nid;
                    acc
                } else {
                    let (acc, next_logits) = m.verify_greedy(next, &suf, &eos);
                    logits = next_logits;
                    acc
                };
                if !has_drafter { m.drop_pending_feats(); }
                if dbg { eprintln!("muse dbg: suffix(o={order},{}) verify({}) {:.1} ms, accepted {}", suf.len(), suf.len() + 1, t0.elapsed().as_secs_f64() * 1e3, accepted.len()); }
                if accepted.is_empty() {
                    suf_misses = (suf_misses + 1).min(3);
                    suf_cool = 4usize << (suf_misses - 1); // 4, 8, 16 token backoff on misses
                } else {
                    suf_misses = 0;
                }
                drafts.0 += suf.len();
                drafts.1 += accepted.len();
                for t in accepted {
                    out.push(t);
                    if !emit(&out, &mut shown) { return (out, false); }
                    if out.len() >= n { return (out, false); }
                }
                continue;
            }
        } else if suf_cool > 0 {
            suf_cool -= 1;
        }
        if block <= 1 && has_drafter && probe_in > 0 {
            // No drafting (low acceptance): the single-token step at the bottom of the loop runs instead; probe back
            // to B = 4 after a while in case the text has become predictable (code, JSON, structured output).
            // Captured rows stay pending so the next commit keeps the drafter's absolute positions aligned.
            probe_in -= 1;
        } else if pause > 0 {
            // Keep the target features. The next draft commits them in a single batch.
            pause -= 1;
        } else if let Some(dflash) = df.as_deref_mut() && spec_on && rem >= 2 {
            if block <= 1 { block = 4.min(max_block); }  // probe back out of B = 1 after a quiet spell
            let feats = m.take_pending_feats();
            let dbg = std::env::var_os("STRATA_MUSE_DEBUG").is_some();
            let t0 = std::time::Instant::now();
            dflash.commit_ctx(&feats, m.device());
            let t1 = std::time::Instant::now();
            let k_eff = rem.min(block - 1);
            let draft = dflash.draft_block(next, m, k_eff);
            let t2 = std::time::Instant::now();
            if !draft.is_empty() {
                let accepted = if fast_gpu {
                    let (acc, nid) = m.verify_greedy_ids(next, &draft, &eos);
                    next_id = nid;
                    acc
                } else {
                    let (acc, next_logits) = m.verify_greedy(next, &draft, &eos);
                    logits = next_logits;
                    acc
                };
                if dbg { eprintln!("muse dbg: commit_ctx {:.1} ms, draft_block({k_eff}->{}) {:.1} ms, verify({}) {:.1} ms, accepted {}", (t1-t0).as_secs_f64()*1e3, draft.len(), (t2-t1).as_secs_f64()*1e3, draft.len()+1, t2.elapsed().as_secs_f64()*1e3, accepted.len()); }
                if fixed.is_none() && draft.len() == block - 1 {
                    if adapt {
                        let b_tried = block;
                        let drafted = draft.len();
                        let (a, r) = update_accept_mle(ema_a, ema_r, accepted.len(), drafted, 0.7);
                        ema_a = a; ema_r = r;
                        let full = accepted.len() >= drafted;
                        // A full match steps up to the next measured block size right away (fast ramp on code/JSON);
                        // otherwise the cost-model argmax picks the best block for the estimated acceptance.
                        block = if full && b_tried < max_block {
                            DFLASH_STEP_MS.iter().map(|&(b, _)| b).filter(|&b| b > b_tried && b <= max_block).min().unwrap_or(b_tried)
                        } else {
                            pick_block(accept_p(ema_a, ema_r), b_tried, max_block, DFLASH_STEP_MS)
                        };
                        if block <= 1 { probe_in = 12; }
                        pause = 0;
                    } else {
                        (block, pause) = next_block(block, accepted.len(), max_block);
                    }
                }
                drafts.0 += draft.len();
                drafts.1 += accepted.len();
                for t in accepted {
                    out.push(t);
                    if !emit(&out, &mut shown) { return (out, false); }
                    if out.len() >= n { return (out, false); }
                }
                continue;
            }
        }
        if fast_gpu {
            next_id = m.step_greedy(next);
        } else {
            logits = m.step(next);
        }
        if !has_drafter { m.drop_pending_feats(); }
    }
    (out, false)
}

/// Public benchmark helper: decode up to `n` tokens with optional DFlash-2 drafter, returning `(tokens_generated, drafts_proposed, drafts_accepted)`.
pub fn bench_decode(
    m: &mut forward::MuseModel,
    df: Option<&mut dflash::MuseDFlash>,
    tok: &Tokenizer,
    logits: Vec<f32>,
    n: usize,
) -> (usize, usize, usize) {
    let mut drafts = (0, 0);
    let mut no_lim = None;
    let (out, _) = decode_tokens(m, df, tok, &mut no_lim, logits, n, &mut drafts, |_| true);
    (out.len(), drafts.0, drafts.1)
}

fn show(s: &str) -> bool {
    print!("{s}");
    std::io::stdout().flush().is_ok()
}

/// Run one draft + verify per block size of the decode ladder (2, 4, 8, 16) on a throwaway context, so the Vulkan
/// pipelines of those verify/draft widths are created before the first request instead of stalling it (each new
/// width costs seconds of driver compiles). `STRATA_MUSE_WARM=0` skips it.
fn warm_spec(m: &mut forward::MuseModel, df: &mut dflash::MuseDFlash, tok: &Tokenizer) {
    if m.device().is_none() || std::env::var("STRATA_MUSE_WARM").ok().as_deref() == Some("0") { return; }
    let t0 = std::time::Instant::now();
    let mut ids = tok.encode("The quick brown fox jumps over the lazy dog.").unwrap_or_default();
    ids.insert(0, tok.token_id(BOS).unwrap_or(200000));
    let seq: Vec<(u32, Option<&[f32]>)> = ids.iter().map(|&t| (t, None)).collect();
    let mut logits = m.prefill_seq_with(&seq, |m| { let feats = m.take_pending_feats(); df.commit_ctx(&feats, m.device()); });
    let mut anchor = crate::grammar::greedy(&mut None, &mut logits);
    let max_block = df.block_size.max(2);
    for b in [2usize, 4, 8, 16].into_iter().filter(|&b| b <= max_block) {
        let feats = m.take_pending_feats();
        df.commit_ctx(&feats, m.device());
        let draft = df.draft_block(anchor, m, b - 1);
        if draft.is_empty() { break; }
        let (_, next) = m.verify_greedy_ids(anchor, &draft, &[]);
        anchor = next;
    }
    m.reset();
    df.reset();
    crate::say!("muse: DFlash verify/draft pipelines warmed in {:.1} s", t0.elapsed().as_secs_f64());
}

// ---------------------------------------------------------------------------------------------------------------
// generate / chat / serve
// ---------------------------------------------------------------------------------------------------------------

pub fn generate(
    g: &Gguf,
    prompt: &str,
    n: usize,
    images: Option<(&[(usize, usize)], &[Vec<Vec<f32>>])>,
    draft_model: Option<&Path>,
) -> Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = forward::MuseModel::new(g)?;
    let mut df = draft_model.map(|p| dflash::MuseDFlash::open(p, m.device_backend())).transpose()?;
    if let Some(d) = &df { m.set_capture_layers(d.target_layers.clone()); m.set_capture_window(d.capture_window()); }
    let max_ctx = m.cfg.n_ctx;
    let imgs = images.unwrap_or((&[], &[]));
    let text = raw_prompt_with_images(prompt, imgs.0.len());
    let seq = prompt_seq(&tok, &text, (!imgs.0.is_empty()).then_some(imgs))?;
    ensure!(!seq.is_empty() && seq.len() < max_ctx, "{}", crate::serve::too_long(seq.len(), max_ctx));
    let logits = m.prefill_seq_with(&seq, |m| {
        if let Some(d) = df.as_mut() { let feats = m.take_pending_feats(); d.commit_ctx(&feats, m.device()); }
    });
    let mut drafts = (0, 0);
    let mut no_lim = None;
    decode_tokens(&mut m, df.as_mut(), &tok, &mut no_lim, logits, n.min(max_ctx - seq.len()), &mut drafts, show);
    println!();
    Ok(())
}

pub fn chat(
    g: &Gguf,
    system: Option<String>,
    n: usize,
    think: bool,
    images: Option<(&[(usize, usize)], &[Vec<Vec<f32>>])>,
    draft_model: Option<&Path>,
) -> Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = forward::MuseModel::new(g)?;
    let mut df = draft_model.map(|p| dflash::MuseDFlash::open(p, m.device_backend())).transpose()?;
    if let Some(d) = &df { m.set_capture_layers(d.target_layers.clone()); m.set_capture_window(d.capture_window()); }
    let max_ctx = m.cfg.n_ctx;
    let effort = effort_for(Some(think), None);
    let stdin = std::io::stdin();
    let mut history: Vec<Msg> = system.into_iter().map(|s| Msg::new("system", &s)).collect();
    let imgs = images.unwrap_or((&[], &[]));
    let mut images_placed = false;
    loop {
        print!("{}", crate::term::prompt());
        std::io::stdout().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 { break; }
        let line = line.trim_end();
        if line.is_empty() { continue; }
        let mut msg = Msg::new("user", line);
        if !images_placed && !imgs.0.is_empty() {
            msg.content = format!("{}{}", IMAGE_MARK.repeat(imgs.0.len()), line);
            msg.images = vec![String::new(); imgs.0.len()];
            images_placed = true;
        }
        history.push(msg);
        let text = render(&history, &[], effort);
        let seq = prompt_seq(&tok, &text, (!imgs.0.is_empty()).then_some(imgs))?;
        if seq.len() >= max_ctx {
            println!("context is full ({max_ctx} tokens); restart the chat");
            break;
        }
        let ids: Vec<u32> = seq.iter().map(|x| x.0).collect();
        let keep = if m.toks.len() < ids.len() && ids.starts_with(&m.toks) {
            m.toks.len()
        } else {
            m.reset();
            if let Some(d) = df.as_mut() { d.reset(); }
            0
        };
        let logits = m.prefill_seq_with(&seq[keep..], |m| {
            if let Some(d) = df.as_mut() { let feats = m.take_pending_feats(); d.commit_ctx(&feats, m.device()); }
        });
        let mut drafts = (0, 0);
        let mut no_lim = None;
        let (out, _) = decode_tokens(&mut m, df.as_mut(), &tok, &mut no_lim, logits, n.min(max_ctx - seq.len()), &mut drafts, |_| true);
        let raw = tok.decode(&out).unwrap_or_default();
        let parsed = parse_reply(&raw, false);
        let shown = if parsed.content.is_empty() { parsed.reasoning.trim() } else { parsed.content.trim() };
        println!("{shown}");
        let mut assist = Msg::new("assistant", parsed.content.trim());
        assist.reasoning = (!parsed.reasoning.is_empty()).then_some(parsed.reasoning.trim().to_string());
        history.push(assist);
    }
    Ok(())
}

pub fn serve<'a>(
    g: &'a Gguf,
    tok: &'a Tokenizer,
    name: &'a str,
    mmproj: Option<std::path::PathBuf>,
    draft_model: Option<std::path::PathBuf>,
    think_default: bool,
) -> Result<crate::serve::Own<'a>> {
    use serde_json::json;
    gpu_defaults();
    let mut m = forward::MuseModel::new(g)?;
    let mut df = draft_model.as_deref().map(|p| dflash::MuseDFlash::open(p, m.device_backend())).transpose()?;
    if let Some(d) = &df { m.set_capture_layers(d.target_layers.clone()); m.set_capture_window(d.capture_window()); }
    crate::serve::warm_up(tok, |ids| { m.prefill(ids); m.reset(); if let Some(d) = df.as_mut() { d.reset(); } })?;
    if let Some(d) = df.as_mut() { warm_spec(&mut m, d, tok); }
    let projector = mmproj.as_deref().map(crate::vision::VisionProjector::open).transpose()?;
    if let Some(p) = &projector { crate::vision::validate_projection(p.cfg(), m.cfg.n_embd)?; }
    let max_ctx = m.cfg.n_ctx;
    let mut state_has_images = false;
    struct TurnCheckpoint {
        model: forward::ModelCheckpoint,
        dflash: Option<dflash::DFlashCheckpoint>,
        logits: Vec<f32>,
    }
    let mut turn_ckpt: Option<TurnCheckpoint> = None;
    Ok(Box::new(move |c: &mut std::net::TcpStream, q: &crate::serve::ChatRequest| {
        let (mut grids, mut embs) = (vec![], vec![]);
        for msg in &q.messages {
            for src in &msg.images {
                let p = projector.as_ref().context("this server has no --mmproj")?;
                let img = crate::vision::load_image(src)?;
                let (feats, nx, ny) = crate::vision::encode_image(p, &img)?;
                grids.push((nx, ny));
                embs.push(feats);
            }
        }
        let has_images = !grids.is_empty();
        let effort = effort_for(Some(q.think.unwrap_or(think_default)), q.reasoning_effort.as_deref());
        let text = render(&q.messages, &q.tools, effort);
        let seq = prompt_seq(tok, &text, has_images.then_some((&grids[..], &embs[..])))?;
        let ids: Vec<u32> = seq.iter().map(|x| x.0).collect();
        ensure!(!ids.is_empty(), "cannot encode prompt");
        ensure!(ids.len() < max_ctx, "{}", crate::serve::too_long(ids.len(), max_ctx));
        let mut lim = crate::grammar::Constraint::new(q, tok)?;
        let t = std::time::Instant::now();
        if q.stream && !q.head_sent { let _ = write!(c, "{}", crate::serve::sse_head(c)); }
        let (keep_seq, logits) = crate::serve::alive(c, q.stream, || {
            let can_reuse = !has_images && !state_has_images;
            if can_reuse && m.toks.len() < ids.len() && ids.starts_with(&m.toks) {
                let k = m.toks.len();
                crate::term::reused(k);
                let l = m.prefill_seq_with(&seq[k..], |m| {
                    if let Some(d) = df.as_mut() { let feats = m.take_pending_feats(); d.commit_ctx(&feats, m.device()); }
                });
                (k, l)
            } else if can_reuse
                && let Some(ck) = &turn_ckpt
                && ck.model.toks.len() <= ids.len()
                && ids.starts_with(&ck.model.toks)
            {
                let k = ck.model.toks.len();
                let restored = m.restore(&ck.model).and_then(|()| {
                    if let (Some(d), Some(dck)) = (df.as_mut(), ck.dflash.as_ref()) {
                        d.restore(dck, m.device())?;
                    }
                    Ok(())
                });
                if restored.is_ok() {
                    crate::term::reused(k);
                    let l = if k == ids.len() {
                        ck.logits.clone()
                    } else {
                        m.prefill_seq_with(&seq[k..], |m| {
                            if let Some(d) = df.as_mut() { let feats = m.take_pending_feats(); d.commit_ctx(&feats, m.device()); }
                        })
                    };
                    (k, l)
                } else {
                    m.reset();
                    if let Some(d) = df.as_mut() { d.reset(); }
                    turn_ckpt = None;
                    crate::term::reused(0);
                    let l = m.prefill_seq_with(&seq, |m| {
                        if let Some(d) = df.as_mut() { let feats = m.take_pending_feats(); d.commit_ctx(&feats, m.device()); }
                    });
                    (0, l)
                }
            } else {
                m.reset();
                if let Some(d) = df.as_mut() { d.reset(); }
                turn_ckpt = None;
                crate::term::reused(0);
                let l = m.prefill_seq_with(&seq, |m| {
                    if let Some(d) = df.as_mut() { let feats = m.take_pending_feats(); d.commit_ctx(&feats, m.device()); }
                });
                (0, l)
            }
        });
        state_has_images = has_images;
        if !has_images {
            turn_ckpt = m.checkpoint().ok().and_then(|mc| {
                let dc = match df.as_ref() {
                    Some(d) => Some(d.checkpoint(m.device()).ok()?),
                    None => None,
                };
                Some(TurnCheckpoint { model: mc, dflash: dc, logits: logits.clone() })
            });
        } else {
            turn_ckpt = None;
        }
        let prefill_s = t.elapsed().as_secs_f64();
        let n = q.max_tokens.unwrap_or(usize::MAX).min(max_ctx - ids.len());
        let mut drafts = (0, 0);
        let mut alive = std::time::Instant::now();
        let tools_allowed = q.tool_calls && !q.tools.is_empty();
        let chunk = |delta: serde_json::Value, fin: Option<&str>| json!({"object": "chat.completion.chunk", "model": name, "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]});
        if q.stream {
            let mut splitter = StreamSplitter::new(tools_allowed, &q.tools, &q.stop);
            let (out, stopped) = decode_tokens(&mut m, df.as_mut(), tok, &mut lim, logits, n, &mut drafts, |piece| {
                let mut wrote = false;
                let keep_going = splitter.push(piece, |kind, s| {
                    wrote = true;
                    let key = match kind { StreamKind::Think => "reasoning_content", StreamKind::Content => "content" };
                    write!(c, "data: {}\n\n", chunk(json!({key: s}), None)).is_ok()
                });
                if !keep_going { return false; }
                if wrote { alive = std::time::Instant::now(); true } else { crate::serve::held(c, &mut alive) }
            });
            splitter.finish(|kind, s| {
                let key = match kind { StreamKind::Think => "reasoning_content", StreamKind::Content => "content" };
                write!(c, "data: {}\n\n", chunk(json!({key: s}), None)).is_ok()
            });
            let stop_hit = stopped || splitter.stop_hit;
            let calls: Vec<_> = splitter.calls.iter().enumerate().map(|(k, (f, a))| {
                json!({"index": k, "id": format!("call_{k}"), "type": "function", "function": {"name": f, "arguments": a.dump()}})
            }).collect();
            let done = if !calls.is_empty() { "tool_calls" } else if stop_hit { "stop" } else { "length" };
            let draft_info = (drafts.0 > 0).then(|| ("DFlash", drafts.0, drafts.1));
            let d = crate::serve::Done { prompt: ids.len(), cached: keep_seq, completion: out.len(), prefill_s, finish: done, drafts: draft_info };
            let timings = d.timings(t);
            let usage = json!({"prompt_tokens": ids.len(), "completion_tokens": out.len(), "total_tokens": ids.len() + out.len(), "prompt_tokens_details": {"cached_tokens": keep_seq}});
            if !calls.is_empty() { let _ = write!(c, "data: {}\n\n", chunk(json!({"tool_calls": calls}), None)); }
            let mut last = chunk(json!({}), Some(done));
            last["usage"] = usage.clone();
            last["timings"] = timings;
            let _ = write!(c, "data: {last}\n\n");
            if q.include_usage { let _ = write!(c, "data: {}\n\n", json!({"object": "chat.completion.chunk", "model": name, "choices": [], "usage": usage})); }
            let _ = write!(c, "data: [DONE]\n\n");
            Ok(d)
        } else {
            let (out, stopped) = decode_tokens(&mut m, df.as_mut(), tok, &mut lim, logits, n, &mut drafts, |_| true);
            let raw = tok.decode(&out).unwrap_or_default();
            let mut parsed = parse_reply_with_tools(&raw, tools_allowed, &q.tools);
            let mut stop_hit = stopped;
            for s in &q.stop {
                let cut = |v: &mut String| {
                    if let Some(p) = v.find(s.as_str()) { v.truncate(p); true } else { false }
                };
                if cut(&mut parsed.content) | cut(&mut parsed.reasoning) { stop_hit = true; }
            }
            let calls: Vec<_> = parsed.calls.iter().enumerate().map(|(k, (f, a))| {
                json!({"id": format!("call_{k}"), "type": "function", "function": {"name": f, "arguments": a.dump()}})
            }).collect();
            let done = if !calls.is_empty() { "tool_calls" } else if stop_hit { "stop" } else { "length" };
            let draft_info = (drafts.0 > 0).then(|| ("DFlash", drafts.0, drafts.1));
            let d = crate::serve::Done { prompt: ids.len(), cached: keep_seq, completion: out.len(), prefill_s, finish: done, drafts: draft_info };
            let timings = d.timings(t);
            let usage = json!({"prompt_tokens": ids.len(), "completion_tokens": out.len(), "total_tokens": ids.len() + out.len(), "prompt_tokens_details": {"cached_tokens": keep_seq}});
            let mut message = json!({"role": "assistant", "content": parsed.content});
            if !parsed.reasoning.is_empty() { message["reasoning_content"] = parsed.reasoning.into(); }
            if !calls.is_empty() { message["tool_calls"] = calls.into(); }
            let b = json!({"object": "chat.completion", "model": name, "choices": [{"index": 0, "message": message, "finish_reason": done}], "usage": usage, "timings": timings});
            crate::serve::send(c, "200 OK", "application/json", &b.to_string());
            Ok(d)
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn muse_block_tracks_acceptance_within_drafter_limits() {
        let mut b = 4;
        for (accepted, expected) in [(3, 8), (7, 16), (15, 16), (11, 16), (3, 8),
                                     (1, 4), (0, 4), (2, 4)] {
            (b, _) = next_block(b, accepted, 16);
            assert_eq!(b, expected);
        }
        assert_eq!(next_block(4, 3, 6), (6, 0));
        assert_eq!(next_block(2, 1, 2), (2, 0));
        assert_eq!(next_block(4, 0, 16), (4, 2));
        assert_eq!(next_block(2, 0, 2), (2, 2));
    }

    #[test]
    fn adaptive_block_follows_measured_cost_curve() {
        let step = DFLASH_STEP_MS;
        // Very high acceptance (p ~ 0.995, long repetitive/structured runs): B = 16; at p ~ 0.97 B = 8 and B = 16
        // are within a few percent and the hysteresis keeps the current block.
        assert_eq!(pick_block(0.995, 8, 16, step), 16);
        assert_eq!(pick_block(0.995, 4, 16, step), 16);
        assert!(matches!(pick_block(0.97, 8, 16, step), 8 | 16));
        // Moderate-high acceptance (p ~ 0.85): B = 8.
        assert_eq!(pick_block(0.85, 4, 16, step), 8);
        // Moderate acceptance (p ~ 0.6): B = 4.
        assert_eq!(pick_block(0.6, 8, 16, step), 4);
        // Low acceptance (p ~ 0.3): no drafting at all (B = 1).
        assert_eq!(pick_block(0.3, 4, 16, step), 1);
        // p = 0.5 sits near the crossover between the warm single-token step and B = 4; with the burst factor it
        // picks B = 4 rather than dropping to the single-token step, and it must never pick B = 8 / 16 there.
        assert_eq!(pick_block(0.5, 4, 16, step), 4);
        assert!(matches!(pick_block(0.5, 1, 16, step), 1 | 4));
        // From the single-token step, p = 0.6 clearly moves back to B = 4.
        assert_eq!(pick_block(0.6, 1, 16, step), 4);
        // Very low acceptance (p = 0.2) still prefers the warm single-token step.
        assert_eq!(pick_block(0.2, 4, 16, step), 1);
    }

    #[test]
    fn accept_mle_handles_censored_full_matches() {
        // Seven of seven drafted tokens accepted: pure successes, no failure event.
        let (a, r) = update_accept_mle(0.0, 0.0, 7, 7, 0.7);
        assert_eq!((a, r), (7.0, 0.0));
        // Two accepted then a mismatch: two successes and one failure.
        let (a, r) = update_accept_mle(0.0, 0.0, 2, 7, 0.7);
        assert_eq!((a, r), (2.0, 1.0));
        // A long run of full matches drives p toward 1; repeated early mismatches drive it below 0.35.
        let (mut a, mut r) = (1.0, 1.0);
        for _ in 0..6 { (a, r) = update_accept_mle(a, r, 15, 15, 0.7); }
        assert!(accept_p(a, r) > 0.95, "p = {}", accept_p(a, r));
        let (mut a, mut r) = (1.0, 1.0);
        for _ in 0..6 { (a, r) = update_accept_mle(a, r, 0, 3, 0.7); }
        assert!(accept_p(a, r) < 0.35, "p = {}", accept_p(a, r));
    }

    #[test]
    fn renders_system_and_user_turns() {
        let p = render(&[Msg::new("user", "hi")], &[], "high");
        assert!(p.starts_with(BOS));
        assert!(p.contains("<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs"));
        assert!(p.contains("Reasoning strength: 256."));
        assert!(p.contains("# Valid recipients: \"self\", \"commentary\", \"user\"."));
        assert!(p.contains("<|start|>user<|message|>hi<|eot|>"));
        assert!(p.ends_with("<|start|>assistant"));
    }

    #[test]
    fn renders_image_marker_without_extra_newlines() {
        let m = Msg::new("user", &format!("look\n{IMAGE_MARK}\ncloser"));
        let p = render(&[m], &[], "low");
        assert!(p.contains(&format!("look{PATCH}closer")));
    }

    #[test]
    fn parses_reasoning_content_and_tool_call() {
        let raw = " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>hi<|eot|>";
        let p = parse_reply(raw, false);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("plan", "hi"));
        let raw = " to=write<|message|><atem:function_calls>\n<atem:invoke name=\"write\">\n<atem:parameter name=\"path\">a.txt</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
        let p = parse_reply(raw, true);
        assert_eq!(p.calls.len(), 1);
        assert_eq!(p.calls[0].0, "write");
    }

    #[test]
    fn parses_bare_assistant_final_reply_as_content() {
        let raw = " to=self<|message|>plan<|eom|><|start|>assistant<|message|>Sliding window attention is local.<|eot|>";
        let p = parse_reply(raw, false);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("plan", "Sliding window attention is local."));
        let raw = " to=self<|message|>plan<|eom|>assistant<|message|>hi<|eot|>";
        let p = parse_reply(raw, false);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("plan", "hi"));
        let p = parse_reply("<|message|>hi<|eot|>", false);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("", "hi"));
        // A multi-turn reply can open with a bare <|message|> reasoning segment.
        let raw = "<|message|>plan<|eom|><|start|>assistant<|message|>Mistral 7B uses it.<|eot|>";
        let p = parse_reply(raw, false);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("plan", "Mistral 7B uses it."));
    }

    #[test]
    fn parses_unspaced_recipient_at_header_start() {
        let raw = r#"to=self<|message|>plan<|eom|><|start|>assistant to=commentary<|message|>checking<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>
<atem:invoke name="get_weather">
<atem:parameter name="city">Denver</atem:parameter>
</atem:invoke>
</atem:function_calls><|eot|>"#;
        let p = parse_reply(raw, true);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("plan", "checking"));
        assert_eq!(p.calls.len(), 1);
        assert_eq!(p.calls[0].0, "get_weather");
        assert_eq!(p.calls[0].1.dump(), r#"{"city": "Denver"}"#);
    }

    #[test]
    fn keeps_existing_recipients_and_skips_unknown_bare_headers() {
        let raw = " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>hi<|eot|>";
        let p = parse_reply(raw, false);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("plan", "hi"));
        let raw = " to=self<|message|>plan<|eom|><|start|>assistant to=commentary<|message|>note<|eot|>";
        let p = parse_reply(raw, false);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("plan", "note"));
        let p = parse_reply("<|start|>user<|message|>not a reply<|eot|>", false);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("", ""));
    }

    #[test]
    fn stream_splitter_emits_live_thinking_content_and_tool_calls() {
        let raw = concat!(
            " to=self<|message|>Step 1: check repo.<|eom|>",
            "<|start|>assistant to=commentary<|message|>Inspecting now.<|eom|>",
            "<|start|>assistant to=bash<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"bash\">\n<atem:parameter name=\"cmd\">ls</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls><|eot|>"
        );
        // Feed 3 bytes at a time so every tag (<|message|>, <|eom|>, <|start|>, <|eot|>) is split across chunks.
        let mut sp = StreamSplitter::new(true, &[], &[]);
        let (mut think, mut content, mut think_chunks) = (String::new(), String::new(), 0usize);
        for chunk in raw.as_bytes().chunks(3) {
            let s = std::str::from_utf8(chunk).unwrap();
            assert!(sp.push(s, |k, t| {
                match k {
                    StreamKind::Think => { think.push_str(t); think_chunks += 1; }
                    StreamKind::Content => content.push_str(t),
                }
                true
            }));
        }
        sp.finish(|k, t| {
            match k {
                StreamKind::Think => think.push_str(t),
                StreamKind::Content => content.push_str(t),
            }
            true
        });
        assert_eq!(think, "Step 1: check repo.");
        assert!(think_chunks >= 3, "expected incremental thinking chunks, got {think_chunks}");
        assert_eq!(content, "Inspecting now.");
        assert_eq!(sp.calls.len(), 1);
        assert_eq!(sp.calls[0].0, "bash");
        assert_eq!(sp.calls[0].1.dump(), r#"{"cmd": "ls"}"#);
    }

    #[test]
    fn stream_splitter_handles_bare_segments_and_stop_strings() {
        let raw = "<|message|>plan<|eom|><|start|>assistant<|message|>final answer<|eot|>";
        let mut sp = StreamSplitter::new(false, &[], &[]);
        let (mut think, mut content) = (String::new(), String::new());
        for ch in raw.chars() {
            let mut b = [0u8; 4];
            sp.push(ch.encode_utf8(&mut b), |k, t| {
                match k {
                    StreamKind::Think => think.push_str(t),
                    StreamKind::Content => content.push_str(t),
                }
                true
            });
        }
        sp.finish(|k, t| {
            match k { StreamKind::Think => think.push_str(t), StreamKind::Content => content.push_str(t) }
            true
        });
        assert_eq!((think.as_str(), content.as_str()), ("plan", "final answer"));

        let stops = vec!["STOP".to_string()];
        let mut sp2 = StreamSplitter::new(false, &[], &stops);
        let mut out = String::new();
        let mut cont = true;
        for ch in " to=user<|message|>hello STOP world".chars() {
            let mut b = [0u8; 4];
            cont = sp2.push(ch.encode_utf8(&mut b), |_, t| { out.push_str(t); true });
            if !cont { break; }
        }
        assert!(!cont && sp2.stop_hit);
        assert_eq!(out, "hello ");
    }

    #[test]
    fn atem_keeps_json_file_contents_as_string_when_schema_says_string() {
        let write_tool: Json = serde_json::from_str(r#"{
            "type": "function",
            "function": {
                "name": "write",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "content": { "type": "string" },
                        "mode": { "type": "integer" }
                    }
                }
            }
        }"#).unwrap();
        let tools = vec![write_tool];
        let json_body = "{\n  \"$schema\": \"https://schema.tauri.app/config/2.0.0\",\n  \"identifier\": \"com.checkup.app\"\n}\n";
        let raw = format!(
            " to=write<|message|><atem:function_calls>\n<atem:invoke name=\"write\">\n<atem:parameter name=\"path\">tauri.conf.json</atem:parameter>\n<atem:parameter name=\"content\">{json_body}</atem:parameter>\n<atem:parameter name=\"mode\">644</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>"
        );
        // Non-streaming parse_reply_with_tools
        let p = parse_reply_with_tools(&raw, true, &tools);
        assert_eq!(p.calls.len(), 1);
        assert_eq!(p.calls[0].0, "write");
        assert_eq!(p.calls[0].1.get("content").as_str(), Some(json_body));
        assert!(matches!(p.calls[0].1.get("mode"), Json::Num(_)));
        // Streaming StreamSplitter
        let mut sp = StreamSplitter::new(true, &tools, &[]);
        sp.push(&raw, |_, _| true);
        sp.finish(|_, _| true);
        assert_eq!(sp.calls.len(), 1);
        assert_eq!(sp.calls[0].1.get("content").as_str(), Some(json_body));
        assert!(matches!(sp.calls[0].1.get("mode"), Json::Num(_)));
    }
}
