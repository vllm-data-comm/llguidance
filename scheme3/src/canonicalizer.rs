use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use anyhow::{ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use llguidance::{
    derivre::{ExprRef, Regex, RegexBuilder, RegexBuilderWire},
    scheme3::BytePermutation,
    toktrie::{TokTrie, TokenId},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use unicode_normalization_alignments::{
    char::{canonical_combining_class, compose},
    UnicodeNormalization,
};

use crate::{
    artifact::{ArtifactBinding, MixedArtifact},
    compiler_abi,
    json::{canonical_digest, canonical_json, parse_json_slice},
    sha256::sha256_hex,
};

pub const MIXED_CANONICALIZER_FORMAT: &str = "mixed-lazy-canonicalizer-v1";
const SIMPLE_PROGRAM: &str = "bytelevel-bpe-v1";
const QWEN3_PROGRAM: &str = "qwen3-nfc-split-bytelevel-bpe-v1";
const QWEN3_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN3_BRANCHES: [&str; 7] = [
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"[^\r\n\p{L}\p{N}]?\p{L}+",
    r"\p{N}",
    r" ?[^\s\p{L}\p{N}]+[\r\n]*",
    r"\s*[\r\n]+",
    r"\s+",
    r"\s+",
];
const QWEN3_36_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN3_36_BRANCHES: [&str; 7] = [
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"\p{N}",
    r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"\s*[\r\n]+",
    r"\s+",
    r"\s+",
];
const GLM_PROGRAM: &str = "glm-split-bytelevel-bpe-v1";
const GLM_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const GLM_BRANCHES: [&str; 7] = [
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"[^\r\n\p{L}\p{N}]?\p{L}+",
    r"\p{N}{1,3}",
    r" ?[^\s\p{L}\p{N}]+[\r\n]*",
    r"\s*[\r\n]+",
    r"\s+",
    r"\s+",
];
const DEEPSEEK_V41_PROGRAM: &str = "deepseek-v41-split-bytelevel-bpe-v1";
const DEEPSEEK_V41_NUMBER_PATTERN: &str = r"\p{N}{1,3}";
const DEEPSEEK_V41_CJK_PATTERN: &str = r"[一-龥぀-ゟ゠-ヿ]+";
const DEEPSEEK_V41_WORD_PATTERN: &str = concat!(
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^"##,
    "\r\n",
    r##"\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##
);
const DEEPSEEK_V41_BRANCHES: [&str; 8] = [
    DEEPSEEK_V41_NUMBER_PATTERN,
    DEEPSEEK_V41_CJK_PATTERN,
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+"##,
    concat!(r"[^", "\r\n", r"\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+"),
    r" ?[\p{P}\p{S}]+[\r\n]*",
    r"\s*[\r\n]+",
    r"\s+",
    r"\s+",
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalTokenization {
    pub token_ids: Vec<TokenId>,
    pub num_fixed: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CanonicalizerDocument {
    format: String,
    compiler_abi: String,
    binding: ArtifactBinding,
    program_sha256: String,
    program: CanonicalizerProgram,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CanonicalizerProgram {
    kind: String,
    utf8_byte_classes: Vec<u8>,
    normalizer: NormalizerProgram,
    regex_builder: RegexBuilderWire,
    split_roots: Vec<u32>,
    split_modes: Vec<SplitMode>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum NormalizerProgram {
    None {},
    Nfc {
        decompositions: Vec<DecompositionEntry>,
        compositions: Vec<CompositionEntry>,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DecompositionEntry {
    source: String,
    ccc: u8,
    decomposition: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CompositionEntry {
    left: String,
    right: String,
    composite: String,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum SplitMode {
    Longest,
    TrailingWhitespace,
}

#[derive(Default)]
enum NormalizerExecution {
    #[default]
    None,
    Nfc {
        decompositions: HashMap<Vec<u8>, (u8, Vec<Vec<u8>>)>,
        compositions: HashMap<(Vec<u8>, Vec<u8>), Vec<u8>>,
    },
}

pub struct MixedCanonicalizer {
    artifact: MixedArtifact,
    document: CanonicalizerDocument,
    sha256: String,
    normalizer: NormalizerExecution,
    regexes: Mutex<Vec<Regex>>,
    greedy_trie: Arc<TokTrie>,
}

impl MixedCanonicalizer {
    pub fn from_native_tokenizer_json(
        native_tokenizer_json: &[u8],
        artifact: &MixedArtifact,
        permutation: &BytePermutation,
    ) -> Result<Self> {
        let source_name = artifact.native_tokenizer_source_name();
        artifact.verify_source_file(source_name, native_tokenizer_json)?;
        artifact.verify_permutation(permutation)?;
        let native = parse_json_slice(native_tokenizer_json)?;
        validate_bpe_model(&native, artifact.bpe_ignore_merges())?;
        let (kind, normalizer, roots, modes) = parse_components(&native, permutation)?;
        let program = CanonicalizerProgram {
            kind: kind.to_string(),
            utf8_byte_classes: mixed_utf8_classes(permutation),
            normalizer,
            regex_builder: roots.0,
            split_roots: roots.1,
            split_modes: modes,
        };
        let document = CanonicalizerDocument {
            format: MIXED_CANONICALIZER_FORMAT.to_string(),
            compiler_abi: compiler_abi(),
            binding: artifact.binding().clone(),
            program_sha256: canonical_digest(&serde_json::to_value(&program)?)?,
            program,
        };
        let raw = canonical_json(&serde_json::to_value(document)?)?;
        Self::from_json_slice(&raw, artifact)
    }

    pub fn from_json_slice(raw: &[u8], artifact: &MixedArtifact) -> Result<Self> {
        let value = parse_json_slice(raw)?;
        let document: CanonicalizerDocument =
            serde_json::from_value(value).context("invalid mixed lazy canonicalizer envelope")?;
        ensure!(
            document.format == MIXED_CANONICALIZER_FORMAT,
            "unsupported mixed canonicalizer format"
        );
        ensure!(
            document.compiler_abi == compiler_abi(),
            "mixed canonicalizer compiler ABI mismatch"
        );
        ensure!(
            &document.binding == artifact.binding(),
            "mixed canonicalizer/tokenizer binding mismatch"
        );
        ensure!(
            canonical_digest(&serde_json::to_value(&document.program)?)? == document.program_sha256,
            "mixed canonicalizer program digest mismatch"
        );
        let canonical = canonical_json(&serde_json::to_value(&document)?)?;
        Self::from_document(document, artifact.clone(), sha256_hex(&[&canonical]))
    }

    fn from_document(
        document: CanonicalizerDocument,
        artifact: MixedArtifact,
        sha256: String,
    ) -> Result<Self> {
        let program = &document.program;
        ensure!(
            program.kind == SIMPLE_PROGRAM
                || program.kind == QWEN3_PROGRAM
                || program.kind == GLM_PROGRAM
                || program.kind == DEEPSEEK_V41_PROGRAM,
            "unsupported mixed canonicalizer program"
        );
        ensure!(
            program.split_roots.len() == program.split_modes.len(),
            "mixed canonicalizer split program length mismatch"
        );
        match program.kind.as_str() {
            SIMPLE_PROGRAM => {
                ensure!(
                    matches!(program.normalizer, NormalizerProgram::None {})
                        && program.split_roots.is_empty(),
                    "invalid simple ByteLevel canonicalizer"
                );
            }
            QWEN3_PROGRAM => {
                ensure!(
                    matches!(program.normalizer, NormalizerProgram::Nfc { .. })
                        && program.split_roots.len() == QWEN3_BRANCHES.len()
                        && program
                            .split_modes
                            .iter()
                            .filter(|mode| matches!(mode, SplitMode::TrailingWhitespace))
                            .count()
                            == 1
                        && matches!(program.split_modes[5], SplitMode::TrailingWhitespace),
                    "invalid Qwen3 canonicalizer program"
                );
            }
            GLM_PROGRAM => {
                ensure!(
                    matches!(program.normalizer, NormalizerProgram::None {})
                        && program.split_roots.len() == GLM_BRANCHES.len()
                        && program
                            .split_modes
                            .iter()
                            .filter(|mode| matches!(mode, SplitMode::TrailingWhitespace))
                            .count()
                            == 1
                        && matches!(program.split_modes[5], SplitMode::TrailingWhitespace),
                    "invalid GLM canonicalizer program"
                );
            }
            DEEPSEEK_V41_PROGRAM => {
                ensure!(
                    matches!(program.normalizer, NormalizerProgram::None {})
                        && program.split_roots.len() == DEEPSEEK_V41_BRANCHES.len()
                        && program
                            .split_modes
                            .iter()
                            .filter(|mode| matches!(mode, SplitMode::TrailingWhitespace))
                            .count()
                            == 1
                        && matches!(program.split_modes[6], SplitMode::TrailingWhitespace),
                    "invalid DeepSeek V4.1 canonicalizer program"
                );
            }
            _ => unreachable!(),
        }
        validate_utf8_classes(&program.utf8_byte_classes)?;
        let builder = RegexBuilder::from_wire(&program.regex_builder)
            .context("importing mixed canonicalizer regex program")?;
        let regexes = program
            .split_roots
            .iter()
            .map(|&root| {
                ensure!(
                    root != 0 && root as usize <= program.regex_builder.nodes.len(),
                    "invalid mixed canonicalizer root ID"
                );
                builder
                    .to_regex_limited(ExprRef::new(root), u64::MAX)
                    .context("compiling mixed canonicalizer root")
            })
            .collect::<Result<Vec<_>>>()?;
        let normalizer =
            NormalizerExecution::from_program(&program.normalizer, &program.utf8_byte_classes)?;
        let greedy_trie = artifact.mixed_trie()?;
        Ok(Self {
            artifact,
            document,
            sha256,
            normalizer,
            regexes: Mutex::new(regexes),
            greedy_trie,
        })
    }

    pub fn to_json(&self) -> Result<Vec<u8>> {
        canonical_json(&serde_json::to_value(&self.document)?)
    }

    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    pub fn binding(&self) -> &ArtifactBinding {
        &self.document.binding
    }

    pub fn tokenize_bytes_marker(&self, mixed: &[u8]) -> Result<CanonicalTokenization> {
        let classes = &self.document.program.utf8_byte_classes;
        let mut token_ids = Vec::new();
        let mut position = 0;
        let mut valid_start = 0;
        while position < mixed.len() {
            let (valid, invalid) = validate_sequence(&mixed[position..], classes);
            if valid != 0 {
                position += valid;
                continue;
            }
            ensure!(invalid != 0, "mixed UTF-8 validator made no progress");
            if valid_start < position {
                token_ids.extend(self.tokenize_valid(&mixed[valid_start..position])?);
            }
            token_ids.extend(
                self.greedy_trie
                    .greedy_tokenize(&mixed[position..position + invalid]),
            );
            position += invalid;
            valid_start = position;
        }
        if valid_start < mixed.len() {
            token_ids.extend(self.tokenize_valid(&mixed[valid_start..])?);
        }
        Ok(CanonicalTokenization {
            token_ids,
            num_fixed: 0,
        })
    }

    fn tokenize_valid(&self, valid: &[u8]) -> Result<Vec<TokenId>> {
        let normalized = match &self.normalizer {
            NormalizerExecution::None => valid.to_vec(),
            NormalizerExecution::Nfc {
                decompositions,
                compositions,
            } => normalize_nfc(
                valid,
                &self.document.program.utf8_byte_classes,
                decompositions,
                compositions,
            ),
        };
        if self.document.program.kind == SIMPLE_PROGRAM {
            return Ok(self.artifact.encode_segment(&normalized));
        }
        let mut regexes = self
            .regexes
            .lock()
            .map_err(|_| anyhow::anyhow!("mixed canonicalizer regex lock poisoned"))?;
        let mut result = Vec::new();
        let mut position = 0;
        let mut gap_start = 0;
        while position < normalized.len() {
            let mut matched = None;
            for (index, regex) in regexes.iter_mut().enumerate() {
                if let Some(length) = longest_split(
                    regex,
                    &normalized[position..],
                    self.document.program.split_modes[index],
                ) {
                    matched = Some(length);
                    break;
                }
            }
            if let Some(length) = matched {
                ensure!(length != 0, "empty mixed pre-tokenizer match");
                if gap_start < position {
                    result.extend(
                        self.artifact
                            .encode_segment(&normalized[gap_start..position]),
                    );
                }
                result.extend(
                    self.artifact
                        .encode_segment(&normalized[position..position + length]),
                );
                position += length;
                gap_start = position;
            } else {
                position += 1;
            }
        }
        if gap_start < normalized.len() {
            result.extend(self.artifact.encode_segment(&normalized[gap_start..]));
        }
        Ok(result)
    }
}

fn validate_bpe_model(native: &Value, artifact_ignore_merges: bool) -> Result<()> {
    let model = native
        .get("model")
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow::anyhow!("native tokenizer model must be an object"))?;
    ensure!(
        model.get("type").and_then(Value::as_str) == Some("BPE"),
        "mixed canonicalizer requires a BPE model"
    );
    let native_ignore_merges = match model.get("ignore_merges") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(value)) => *value,
        Some(_) => anyhow::bail!("native BPE ignore_merges must be a boolean"),
    };
    ensure!(
        native_ignore_merges == artifact_ignore_merges,
        "native tokenizer/artifact BPE ignore_merges mismatch"
    );
    ensure!(
        model.get("dropout").is_none_or(Value::is_null)
            && model.get("unk_token").is_none_or(Value::is_null)
            && model
                .get("continuing_subword_prefix")
                .and_then(Value::as_str)
                .unwrap_or("")
                .is_empty()
            && model
                .get("end_of_word_suffix")
                .and_then(Value::as_str)
                .unwrap_or("")
                .is_empty()
            && !model
                .get("fuse_unk")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            && !model
                .get("byte_fallback")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        "unsupported native BPE options"
    );
    Ok(())
}

type ParsedComponents = (
    &'static str,
    NormalizerProgram,
    (RegexBuilderWire, Vec<u32>),
    Vec<SplitMode>,
);

fn parse_components(native: &Value, permutation: &BytePermutation) -> Result<ParsedComponents> {
    let normalizer = native.get("normalizer").unwrap_or(&Value::Null);
    let pre_tokenizer = native
        .get("pre_tokenizer")
        .ok_or_else(|| anyhow::anyhow!("native tokenizer has no pre-tokenizer"))?;
    if normalizer.is_null() && is_plain_bytelevel(pre_tokenizer) {
        let mut builder = RegexBuilder::new();
        let root = builder.mk_regex("a")?;
        let (builder, _) = builder.conjugate_bytes(&[root], permutation.forward())?;
        return Ok((
            SIMPLE_PROGRAM,
            NormalizerProgram::None {},
            (builder.export_wire(), vec![]),
            vec![],
        ));
    }
    let sequence = pre_tokenizer
        .as_object()
        .filter(|value| value.get("type").and_then(Value::as_str) == Some("Sequence"))
        .and_then(|value| value.get("pretokenizers"))
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("unsupported native pre-tokenizer sequence"))?;
    if sequence.len() == 4 {
        return parse_deepseek_v41_components(sequence, normalizer, permutation);
    }
    ensure!(
        sequence.len() == 2,
        "unsupported native pre-tokenizer sequence"
    );
    let split = sequence[0]
        .as_object()
        .filter(|value| value.get("type").and_then(Value::as_str) == Some("Split"))
        .ok_or_else(|| anyhow::anyhow!("native canonicalizer requires Split pre-tokenizer"))?;
    ensure!(
        split.get("behavior").and_then(Value::as_str) == Some("Isolated")
            && split.get("invert").and_then(Value::as_bool) == Some(false),
        "unsupported native Split pattern or behavior"
    );
    let pattern = split
        .get("pattern")
        .and_then(|pattern| pattern.get("Regex"))
        .and_then(Value::as_str);
    let (kind, branches) = if pattern == Some(QWEN3_PATTERN) {
        (QWEN3_PROGRAM, &QWEN3_BRANCHES)
    } else if pattern == Some(QWEN3_36_PATTERN) {
        (QWEN3_PROGRAM, &QWEN3_36_BRANCHES)
    } else if pattern == Some(GLM_PATTERN) {
        (GLM_PROGRAM, &GLM_BRANCHES)
    } else {
        anyhow::bail!("unsupported native Split pattern or behavior");
    };
    let (normalizer, trim_offsets) = if kind == GLM_PROGRAM {
        ensure!(
            normalizer.is_null(),
            "GLM canonicalizer requires no normalizer"
        );
        (NormalizerProgram::None {}, true)
    } else {
        ensure!(
            normalizer.as_object().is_some_and(|value| {
                value.len() == 1 && value.get("type").and_then(Value::as_str) == Some("NFC")
            }),
            "Qwen3 canonicalizer requires NFC normalizer"
        );
        (compile_nfc(permutation), false)
    };
    ensure!(
        is_bytelevel(&sequence[1], trim_offsets),
        "native canonicalizer requires final plain ByteLevel"
    );
    let mut builder = RegexBuilder::new();
    let roots = branches
        .iter()
        .map(|pattern| builder.mk_regex(pattern))
        .collect::<Result<Vec<_>>>()?;
    let (builder, roots) = builder.conjugate_bytes(&roots, permutation.forward())?;
    let roots = roots.into_iter().map(|root| root.as_u32()).collect();
    let modes = [
        SplitMode::Longest,
        SplitMode::Longest,
        SplitMode::Longest,
        SplitMode::Longest,
        SplitMode::Longest,
        SplitMode::TrailingWhitespace,
        SplitMode::Longest,
    ]
    .to_vec();
    Ok((kind, normalizer, (builder.export_wire(), roots), modes))
}

fn parse_deepseek_v41_components(
    sequence: &[Value],
    normalizer: &Value,
    permutation: &BytePermutation,
) -> Result<ParsedComponents> {
    ensure!(
        normalizer.as_object().is_some_and(|value| {
            value.len() == 2
                && value.get("type").and_then(Value::as_str) == Some("Sequence")
                && value
                    .get("normalizers")
                    .and_then(Value::as_array)
                    .is_some_and(Vec::is_empty)
        }),
        "DeepSeek V4.1 canonicalizer requires an identity Sequence normalizer"
    );
    for (value, expected) in sequence[..3].iter().zip([
        DEEPSEEK_V41_NUMBER_PATTERN,
        DEEPSEEK_V41_CJK_PATTERN,
        DEEPSEEK_V41_WORD_PATTERN,
    ]) {
        let split = value
            .as_object()
            .filter(|value| value.get("type").and_then(Value::as_str) == Some("Split"))
            .ok_or_else(|| {
                anyhow::anyhow!("DeepSeek V4.1 canonicalizer requires Split pre-tokenizers")
            })?;
        ensure!(
            split.get("behavior").and_then(Value::as_str) == Some("Isolated")
                && split.get("invert").and_then(Value::as_bool) == Some(false)
                && split
                    .get("pattern")
                    .and_then(|pattern| pattern.get("Regex"))
                    .and_then(Value::as_str)
                    == Some(expected),
            "unsupported DeepSeek V4.1 Split pattern or behavior"
        );
    }
    ensure!(
        is_bytelevel(&sequence[3], true),
        "DeepSeek V4.1 canonicalizer requires final plain ByteLevel"
    );
    let mut builder = RegexBuilder::new();
    let roots = DEEPSEEK_V41_BRANCHES
        .iter()
        .map(|pattern| builder.mk_regex(pattern))
        .collect::<Result<Vec<_>>>()?;
    let (builder, roots) = builder.conjugate_bytes(&roots, permutation.forward())?;
    let roots = roots.into_iter().map(|root| root.as_u32()).collect();
    let mut modes = [SplitMode::Longest; DEEPSEEK_V41_BRANCHES.len()];
    modes[6] = SplitMode::TrailingWhitespace;
    Ok((
        DEEPSEEK_V41_PROGRAM,
        NormalizerProgram::None {},
        (builder.export_wire(), roots),
        modes.to_vec(),
    ))
}

fn is_bytelevel(value: &Value, trim_offsets: bool) -> bool {
    value.as_object().is_some_and(|object| {
        object.get("type").and_then(Value::as_str) == Some("ByteLevel")
            && object.get("add_prefix_space").and_then(Value::as_bool) == Some(false)
            && object.get("trim_offsets").and_then(Value::as_bool) == Some(trim_offsets)
            && !object
                .get("use_regex")
                .and_then(Value::as_bool)
                .unwrap_or(false)
    })
}

fn is_plain_bytelevel(value: &Value) -> bool {
    is_bytelevel(value, false)
}

fn compile_nfc(permutation: &BytePermutation) -> NormalizerProgram {
    let mut decompositions = Vec::new();
    let mut compositions = Vec::new();
    let mut seen_compositions = HashMap::new();
    for codepoint in 0..=0x10ffffu32 {
        let Some(character) = char::from_u32(codepoint) else {
            continue;
        };
        let source = character.to_string();
        let decomposed: Vec<char> = source
            .as_str()
            .nfd()
            .map(|(character, _)| character)
            .collect();
        let ccc = canonical_combining_class(character);
        if ccc != 0 || decomposed != [character] {
            decompositions.push(DecompositionEntry {
                source: encode_mixed_char(character, permutation),
                ccc,
                decomposition: decomposed
                    .iter()
                    .map(|&character| encode_mixed_char(character, permutation))
                    .collect(),
            });
        }
        if decomposed.len() > 1 {
            let mut current = decomposed[0];
            let mut complete = true;
            for &next in &decomposed[1..] {
                if let Some(composite) = compose(current, next) {
                    let key = (current, next);
                    if let Some(previous) = seen_compositions.insert(key, composite) {
                        debug_assert_eq!(previous, composite);
                    } else {
                        compositions.push(CompositionEntry {
                            left: encode_mixed_char(current, permutation),
                            right: encode_mixed_char(next, permutation),
                            composite: encode_mixed_char(composite, permutation),
                        });
                    }
                    current = composite;
                } else {
                    complete = false;
                    break;
                }
            }
            if complete {
                debug_assert_eq!(
                    current
                        .to_string()
                        .as_str()
                        .nfd()
                        .map(|(character, _)| character)
                        .collect::<Vec<_>>(),
                    decomposed
                );
            }
        }
    }
    NormalizerProgram::Nfc {
        decompositions,
        compositions,
    }
}

fn encode_mixed_char(character: char, permutation: &BytePermutation) -> String {
    let mut buffer = [0; 4];
    BASE64.encode(permutation.map_bytes(character.encode_utf8(&mut buffer).as_bytes()))
}

impl NormalizerExecution {
    fn from_program(program: &NormalizerProgram, classes: &[u8]) -> Result<Self> {
        match program {
            NormalizerProgram::None {} => Ok(Self::None),
            NormalizerProgram::Nfc {
                decompositions: decomposition_entries,
                compositions: composition_entries,
            } => {
                let mut decompositions = HashMap::new();
                for entry in decomposition_entries {
                    let source = decode_mixed_char(&entry.source, classes)?;
                    let decomposition = entry
                        .decomposition
                        .iter()
                        .map(|value| decode_mixed_char(value, classes))
                        .collect::<Result<Vec<_>>>()?;
                    ensure!(!decomposition.is_empty(), "empty NFC decomposition");
                    ensure!(
                        decompositions
                            .insert(source, (entry.ccc, decomposition))
                            .is_none(),
                        "duplicate NFC decomposition"
                    );
                }
                let mut compositions = HashMap::new();
                for entry in composition_entries {
                    let left = decode_mixed_char(&entry.left, classes)?;
                    let right = decode_mixed_char(&entry.right, classes)?;
                    let composite = decode_mixed_char(&entry.composite, classes)?;
                    ensure!(
                        compositions.insert((left, right), composite).is_none(),
                        "duplicate NFC composition"
                    );
                }
                Ok(Self::Nfc {
                    decompositions,
                    compositions,
                })
            }
        }
    }
}

fn decode_mixed_char(encoded: &str, classes: &[u8]) -> Result<Vec<u8>> {
    let raw = BASE64.decode(encoded)?;
    ensure!(BASE64.encode(&raw) == encoded, "non-canonical NFC base64");
    let (valid, invalid) = validate_sequence(&raw, classes);
    ensure!(
        valid == raw.len() && invalid == 0,
        "NFC entry is not one mixed UTF-8 character"
    );
    Ok(raw)
}

#[derive(Clone)]
struct Atom {
    bytes: Vec<u8>,
    ccc: u8,
}

fn normalize_nfc(
    input: &[u8],
    classes: &[u8],
    decompositions: &HashMap<Vec<u8>, (u8, Vec<Vec<u8>>)>,
    compositions: &HashMap<(Vec<u8>, Vec<u8>), Vec<u8>>,
) -> Vec<u8> {
    let mut atoms = Vec::new();
    let mut position = 0;
    while position < input.len() {
        let (length, invalid) = validate_sequence(&input[position..], classes);
        debug_assert!(length > 0 && invalid == 0);
        let source = &input[position..position + length];
        position += length;
        let characters = decompositions
            .get(source)
            .map(|(_, decomposition)| decomposition.clone())
            .unwrap_or_else(|| vec![source.to_vec()]);
        for character in characters {
            let character_ccc = decompositions
                .get(&character)
                .map(|entry| entry.0)
                .unwrap_or(0);
            atoms.push(Atom {
                bytes: character.clone(),
                ccc: character_ccc,
            });
            if character_ccc != 0 {
                let mut index = atoms.len() - 1;
                while index > 0 && atoms[index - 1].ccc > character_ccc && atoms[index - 1].ccc != 0
                {
                    atoms.swap(index, index - 1);
                    index -= 1;
                }
            }
        }
    }
    let mut output: Vec<Atom> = Vec::new();
    let mut starter: Option<usize> = None;
    let mut last_ccc: Option<u8> = None;
    for atom in atoms {
        let ccc = atom.ccc;
        let Some(starter_index) = starter else {
            output.push(atom);
            if ccc == 0 {
                starter = Some(output.len() - 1);
            }
            continue;
        };
        let blocked = last_ccc.is_some_and(|last| last >= ccc);
        if !blocked {
            if let Some(composite) =
                compositions.get(&(output[starter_index].bytes.clone(), atom.bytes.clone()))
            {
                output[starter_index].bytes = composite.clone();
                continue;
            }
        }
        output.push(atom);
        if ccc == 0 {
            starter = Some(output.len() - 1);
            last_ccc = None;
        } else {
            last_ccc = Some(ccc);
        }
    }
    output.into_iter().flat_map(|atom| atom.bytes).collect()
}

fn longest_split(regex: &mut Regex, input: &[u8], mode: SplitMode) -> Option<usize> {
    let mut state = regex.initial_state();
    let mut accepting = Vec::new();
    if regex.lookahead_len_for_state(state) == Some(0) {
        accepting.push(0);
    }
    for (index, &byte) in input.iter().enumerate() {
        state = regex.transition(state, byte);
        if state.is_dead() {
            break;
        }
        if regex.lookahead_len_for_state(state) == Some(0) {
            accepting.push(index + 1);
        }
    }
    match mode {
        SplitMode::Longest => accepting.last().copied().filter(|&length| length != 0),
        SplitMode::TrailingWhitespace => {
            if accepting.last().copied() == Some(input.len()) {
                Some(input.len()).filter(|&length| length != 0)
            } else {
                accepting
                    .iter()
                    .rev()
                    .nth(1)
                    .copied()
                    .filter(|&length| length != 0)
            }
        }
    }
}

const ASCII: u8 = 0;
const CONT_80_8F: u8 = 1;
const CONT_90_9F: u8 = 2;
const CONT_A0_BF: u8 = 3;
const LEAD_2: u8 = 4;
const LEAD_E0: u8 = 5;
const LEAD_ED: u8 = 6;
const LEAD_3: u8 = 7;
const LEAD_F0: u8 = 8;
const LEAD_F4: u8 = 9;
const LEAD_4: u8 = 10;
const INVALID_LEAD: u8 = 11;

fn native_utf8_class(byte: u8) -> u8 {
    match byte {
        0x00..=0x7f => ASCII,
        0x80..=0x8f => CONT_80_8F,
        0x90..=0x9f => CONT_90_9F,
        0xa0..=0xbf => CONT_A0_BF,
        0xc2..=0xdf => LEAD_2,
        0xe0 => LEAD_E0,
        0xed => LEAD_ED,
        0xe1..=0xec | 0xee..=0xef => LEAD_3,
        0xf0 => LEAD_F0,
        0xf4 => LEAD_F4,
        0xf1..=0xf3 => LEAD_4,
        _ => INVALID_LEAD,
    }
}

fn mixed_utf8_classes(permutation: &BytePermutation) -> Vec<u8> {
    let mut classes = [INVALID_LEAD; 256];
    for native in 0..=255u8 {
        let mixed = permutation.map_bytes(&[native])[0];
        classes[mixed as usize] = native_utf8_class(native);
    }
    classes.to_vec()
}

fn validate_utf8_classes(classes: &[u8]) -> Result<()> {
    ensure!(
        classes.len() == 256,
        "mixed UTF-8 class table must have 256 entries"
    );
    let mut native_counts = [0usize; INVALID_LEAD as usize + 1];
    let mut mixed_counts = [0usize; INVALID_LEAD as usize + 1];
    for native in 0..=255u8 {
        native_counts[native_utf8_class(native) as usize] += 1;
    }
    for &class in classes {
        ensure!(class <= INVALID_LEAD, "invalid mixed UTF-8 byte class");
        mixed_counts[class as usize] += 1;
    }
    ensure!(
        native_counts == mixed_counts,
        "mixed UTF-8 class histogram mismatch"
    );
    Ok(())
}

fn continuation(class: u8) -> bool {
    matches!(class, CONT_80_8F | CONT_90_9F | CONT_A0_BF)
}

fn validate_sequence(input: &[u8], classes: &[u8]) -> (usize, usize) {
    debug_assert!(!input.is_empty());
    let class = |index: usize| classes[input[index] as usize];
    match class(0) {
        ASCII => (1, 0),
        LEAD_2 => validate_multibyte(
            input,
            classes,
            2,
            class_or_none(input, classes, 1).is_some_and(continuation),
        ),
        LEAD_E0 => validate_multibyte(
            input,
            classes,
            3,
            class_or_none(input, classes, 1) == Some(CONT_A0_BF),
        ),
        LEAD_ED => validate_multibyte(
            input,
            classes,
            3,
            matches!(
                class_or_none(input, classes, 1),
                Some(CONT_80_8F | CONT_90_9F)
            ),
        ),
        LEAD_3 => validate_multibyte(
            input,
            classes,
            3,
            class_or_none(input, classes, 1).is_some_and(continuation),
        ),
        LEAD_F0 => validate_multibyte(
            input,
            classes,
            4,
            matches!(
                class_or_none(input, classes, 1),
                Some(CONT_90_9F | CONT_A0_BF)
            ),
        ),
        LEAD_F4 => validate_multibyte(
            input,
            classes,
            4,
            class_or_none(input, classes, 1) == Some(CONT_80_8F),
        ),
        LEAD_4 => validate_multibyte(
            input,
            classes,
            4,
            class_or_none(input, classes, 1).is_some_and(continuation),
        ),
        _ => (0, 1),
    }
}

fn class_or_none(input: &[u8], classes: &[u8], index: usize) -> Option<u8> {
    input.get(index).map(|&byte| classes[byte as usize])
}

fn validate_multibyte(
    input: &[u8],
    classes: &[u8],
    width: usize,
    valid_second: bool,
) -> (usize, usize) {
    if input.len() == 1 {
        return (0, 1);
    }
    if !valid_second {
        return (0, 1);
    }
    if width == 2 {
        return (2, 0);
    }
    if input.len() == 2 {
        return (0, 2);
    }
    if !continuation(classes[input[2] as usize]) {
        return (0, 2);
    }
    if width == 3 {
        return (3, 0);
    }
    if input.len() == 3 {
        return (0, 3);
    }
    if !continuation(classes[input[3] as usize]) {
        return (0, 3);
    }
    (4, 0)
}
