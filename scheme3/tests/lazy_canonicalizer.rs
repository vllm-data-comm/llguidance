use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use llguidance::{
    api::{ParserLimits, TopLevelGrammar},
    toktrie::{TokEnv, TokenizerEnv},
    HashMap,
};
use llguidance_scheme3::{
    canonical_payload_digest, permutation_commitment, BytePermutation, MixedArtifact,
    MixedCanonicalizer, PreparedMixedGrammar,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokenizers::{models::bpe::BPE, pre_tokenizers::byte_level::ByteLevel, AddedToken, Tokenizer};
use toktrie_hf_tokenizers::ByteTokenizer;

const PROFILE: &str = "123e4567-e89b-42d3-a456-426614174000";

fn identity() -> BytePermutation {
    BytePermutation::new(std::array::from_fn(|idx| idx as u8)).unwrap()
}

fn reverse() -> BytePermutation {
    BytePermutation::new(std::array::from_fn(|idx| 255 - idx as u8)).unwrap()
}

fn rehash(envelope: &mut Value) {
    envelope["sha256"] = Value::String(canonical_payload_digest(&envelope["payload"]).unwrap());
}

fn byte_alphabet() -> Vec<u8> {
    let mut bytes: Vec<u8> = (b'!'..=b'~')
        .chain(0xa1..=0xac)
        .chain(0xae..=0xff)
        .collect();
    for byte in 0..=255u8 {
        if !bytes.contains(&byte) {
            bytes.push(byte);
        }
    }
    bytes
}

fn native_byte_id(byte: u8) -> u32 {
    byte as u32
}

fn byte_spelling(byte: u8) -> String {
    let alphabet = byte_alphabet();
    let index = alphabet
        .iter()
        .position(|&candidate| candidate == byte)
        .unwrap();
    let codepoint = if index < 188 {
        byte as u32
    } else {
        256 + (index - 188) as u32
    };
    char::from_u32(codepoint).unwrap().to_string()
}

fn native_tokenizer_json() -> Vec<u8> {
    let mut vocab = HashMap::default();
    for byte in 0..=255u8 {
        vocab.insert(byte_spelling(byte), byte as u32);
    }
    for (id, spelling) in ["ab", "bc", "abc", "aa", "aaaa"].into_iter().enumerate() {
        vocab.insert(spelling.to_string(), 256 + id as u32);
    }
    let merges = ["a b", "b c", "ab c", "a bc", "a a", "aa aa"]
        .into_iter()
        .map(|merge| merge.split_once(' ').unwrap())
        .map(|(left, right)| (left.to_string(), right.to_string()))
        .collect();
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .build()
        .unwrap();
    let mut tokenizer = Tokenizer::new(bpe);
    tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, false, false)));
    tokenizer.with_decoder(Some(ByteLevel::new(false, false, false)));
    tokenizer
        .add_special_tokens(vec![AddedToken::from("<eos>", true)])
        .unwrap();
    tokenizer.to_string(false).unwrap().into_bytes()
}

fn toy_envelope(native_json: &[u8], permutation: &BytePermutation) -> Value {
    let mut ordinary = Vec::new();
    for byte in 0..=255u8 {
        ordinary.push(json!([
            native_byte_id(byte),
            BASE64.encode(permutation.map_bytes(&[byte]))
        ]));
    }
    for (id, bytes) in [
        (256, b"ab".as_slice()),
        (257, b"bc".as_slice()),
        (258, b"abc".as_slice()),
        (259, b"aa".as_slice()),
        (260, b"aaaa".as_slice()),
    ] {
        ordinary.push(json!([id, BASE64.encode(permutation.map_bytes(bytes))]));
    }
    let payload = json!({
        "format": "mixed-byte-bpe-v1",
        "profile_id": PROFILE,
        "source": {
            "model_id": "toy",
            "revision": "1",
            "files_sha256": {"tokenizer.json": hex_digest(native_json)}
        },
        "model_vocab_size": 301,
        "ordinary_vocab": ordinary,
        "merges": [
            [native_byte_id(b'a'), native_byte_id(b'b'), 256, 0],
            [native_byte_id(b'b'), native_byte_id(b'c'), 257, 1],
            [256, native_byte_id(b'c'), 258, 2],
            [native_byte_id(b'a'), 257, 258, 3],
            [native_byte_id(b'a'), native_byte_id(b'a'), 259, 4],
            [259, 259, 260, 5]
        ],
        "added_tokens": [{
            "id": 261,
            "bytes": BASE64.encode(permutation.map_bytes(b"<eos>")),
            "flags": {
                "special": true, "normalized": false, "single_word": false,
                "lstrip": false, "rstrip": false
            }
        }],
        "control_ids": {
            "tokenizer_eos": [261], "model_eos": [261], "generation_eos": [261],
            "generation_bos": [], "generation_pad": []
        },
        "input_contract": "canonical-presegmented-bytes-v1",
        "permutation_commitment": permutation_commitment(PROFILE, permutation).unwrap()
    });
    let mut envelope = json!({"payload": payload, "sha256": "0".repeat(64)});
    rehash(&mut envelope);
    envelope
}

fn hex_digest(raw: &[u8]) -> String {
    Sha256::digest(raw)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn fixture(permutation: &BytePermutation) -> (Vec<u8>, MixedArtifact, TokEnv) {
    let native_json = native_tokenizer_json();
    let artifact = MixedArtifact::from_value(toy_envelope(&native_json, permutation)).unwrap();
    let native = ByteTokenizer::from_json_bytes(&native_json)
        .unwrap()
        .into_tok_env(None)
        .unwrap();
    (native_json, artifact, native)
}

#[test]
fn bytelevel_bpe_matches_native_ids_in_mixed_byte_domain() {
    for permutation in [identity(), reverse()] {
        let (native_json, artifact, native) = fixture(&permutation);
        let canonicalizer =
            MixedCanonicalizer::from_native_tokenizer_json(&native_json, &artifact, &permutation)
                .unwrap();
        let raw = canonicalizer.to_json().unwrap();
        let canonicalizer = MixedCanonicalizer::from_json_slice(&raw, &artifact).unwrap();
        for native_bytes in [
            b"".as_slice(),
            b"a",
            b"ab",
            b"abc",
            b"aaaa",
            b"ababa",
            b"hello world\n",
            b"\xffa\xc0\xaf\xe2\x82",
        ] {
            let mixed = permutation.map_bytes(native_bytes);
            let expected = native.tokenize_bytes(native_bytes);
            let actual = canonicalizer.tokenize_bytes_marker(&mixed).unwrap();
            assert_eq!(actual.token_ids, expected, "native bytes: {native_bytes:?}");
            assert_eq!(actual.num_fixed, 0);
        }
    }
}

#[test]
fn qwen36_split_matches_native_hf_token_ids() {
    const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

    for permutation in [identity(), reverse()] {
        let mut native: Value = serde_json::from_slice(&native_tokenizer_json()).unwrap();
        native["normalizer"] = json!({"type": "NFC"});
        native["pre_tokenizer"] = json!({
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": PATTERN},
                    "behavior": "Isolated",
                    "invert": false
                },
                native["pre_tokenizer"].clone()
            ]
        });
        let native_json = serde_json::to_vec(&native).unwrap();
        let artifact = MixedArtifact::from_value(toy_envelope(&native_json, &permutation)).unwrap();
        let native = ByteTokenizer::from_json_bytes(&native_json)
            .unwrap()
            .into_tok_env(None)
            .unwrap();
        let canonicalizer =
            MixedCanonicalizer::from_native_tokenizer_json(&native_json, &artifact, &permutation)
                .unwrap();
        let raw = canonicalizer.to_json().unwrap();
        let canonicalizer = MixedCanonicalizer::from_json_slice(&raw, &artifact).unwrap();

        for text in [
            "hello world",
            "I'm you're they'll we'd it's",
            "é e\u{301} Å A\u{30a}",
            "각 한글 \u{1100}\u{1161}\u{11a8}",
            "a\u{301}\u{301}\u{300} blocked\u{5}\u{301}",
            "{\"name\":\"value\",\"count\":12}",
            "  spaces  \n\nnext\tline  x",
        ] {
            let native_bytes = text.as_bytes();
            let mixed = permutation.map_bytes(native_bytes);
            let actual = canonicalizer.tokenize_bytes_marker(&mixed).unwrap();
            assert_eq!(
                actual.token_ids,
                native.tokenize_bytes(native_bytes),
                "text: {text:?}"
            );
            assert_eq!(actual.num_fixed, 0);
        }
    }
}

#[test]
fn glm_split_and_ignore_merges_match_native_hf_token_ids() {
    const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

    for permutation in [identity(), reverse()] {
        let mut native: Value = serde_json::from_slice(&native_tokenizer_json()).unwrap();
        native["normalizer"] = Value::Null;
        native["pre_tokenizer"] = json!({
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": PATTERN},
                    "behavior": "Isolated",
                    "invert": false
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": true,
                    "use_regex": false
                }
            ]
        });
        native["model"]["ignore_merges"] = json!(true);
        for (spelling, id) in [("12", 262), ("123", 263), ("1234", 264)] {
            native["model"]["vocab"][spelling] = json!(id);
        }
        let native_json = serde_json::to_vec(&native).unwrap();
        let mut envelope = toy_envelope(&native_json, &permutation);
        envelope["payload"]["bpe_ignore_merges"] = json!(true);
        for (id, bytes) in [
            (262, b"12".as_slice()),
            (263, b"123".as_slice()),
            (264, b"1234".as_slice()),
        ] {
            envelope["payload"]["ordinary_vocab"]
                .as_array_mut()
                .unwrap()
                .push(json!([id, BASE64.encode(permutation.map_bytes(bytes))]));
        }
        rehash(&mut envelope);
        let artifact = MixedArtifact::from_value(envelope).unwrap();
        let native = ByteTokenizer::from_json_bytes(&native_json)
            .unwrap()
            .into_tok_env(None)
            .unwrap();
        let canonicalizer =
            MixedCanonicalizer::from_native_tokenizer_json(&native_json, &artifact, &permutation)
                .unwrap();
        let raw = canonicalizer.to_json().unwrap();
        let document: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(document["program"]["kind"], "glm-split-bytelevel-bpe-v1");
        let canonicalizer = MixedCanonicalizer::from_json_slice(&raw, &artifact).unwrap();

        for text in [
            "hello world",
            "I'm you're they'll we'd it's",
            "0 1 12 123 1234 12345 123456 1234567",
            "{\"name\":\"value\",\"count\":12345}",
            "  spaces  \n\nnext\tline  x",
            "中文混合 English 1234",
            "é e\u{301} Å A\u{30a}",
        ] {
            let native_bytes = text.as_bytes();
            let mixed = permutation.map_bytes(native_bytes);
            let actual = canonicalizer.tokenize_bytes_marker(&mixed).unwrap();
            assert_eq!(
                actual.token_ids,
                native.tokenize_bytes(native_bytes),
                "text: {text:?}"
            );
            assert_eq!(actual.num_fixed, 0);
        }
        for native_bytes in [b"\xffa".as_slice(), b"a\xc0\xaf", b"\xe2\x82"] {
            let mixed = permutation.map_bytes(native_bytes);
            let actual = canonicalizer.tokenize_bytes_marker(&mixed).unwrap();
            assert_eq!(
                actual.token_ids,
                native.tokenize_bytes(native_bytes),
                "native bytes: {native_bytes:?}"
            );
        }
    }
}

#[test]
fn deepseek_v41_split_sequence_matches_native_hf_token_ids() {
    const NUMBER_PATTERN: &str = r"\p{N}{1,3}";
    const CJK_PATTERN: &str = r"[一-龥぀-ゟ゠-ヿ]+";
    const WORD_PATTERN: &str = concat!(
        r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^"##,
        "\r\n",
        r##"\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##
    );

    for permutation in [identity(), reverse()] {
        let mut native: Value = serde_json::from_slice(&native_tokenizer_json()).unwrap();
        native["normalizer"] = json!({"type": "Sequence", "normalizers": []});
        native["pre_tokenizer"] = json!({
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": NUMBER_PATTERN},
                    "behavior": "Isolated",
                    "invert": false
                },
                {
                    "type": "Split",
                    "pattern": {"Regex": CJK_PATTERN},
                    "behavior": "Isolated",
                    "invert": false
                },
                {
                    "type": "Split",
                    "pattern": {"Regex": WORD_PATTERN},
                    "behavior": "Isolated",
                    "invert": false
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": true,
                    "use_regex": false
                }
            ]
        });
        for (spelling, id) in [("12", 262), ("123", 263), ("1234", 264)] {
            native["model"]["vocab"][spelling] = json!(id);
        }
        native["model"]["merges"].as_array_mut().unwrap().extend([
            json!(["1", "2"]),
            json!(["12", "3"]),
            json!(["123", "4"]),
        ]);
        let native_json = serde_json::to_vec(&native).unwrap();
        let mut envelope = toy_envelope(&native_json, &permutation);
        for (id, bytes) in [
            (262, b"12".as_slice()),
            (263, b"123".as_slice()),
            (264, b"1234".as_slice()),
        ] {
            envelope["payload"]["ordinary_vocab"]
                .as_array_mut()
                .unwrap()
                .push(json!([id, BASE64.encode(permutation.map_bytes(bytes))]));
        }
        envelope["payload"]["merges"]
            .as_array_mut()
            .unwrap()
            .extend([
                json!([native_byte_id(b'1'), native_byte_id(b'2'), 262, 6]),
                json!([262, native_byte_id(b'3'), 263, 7]),
                json!([263, native_byte_id(b'4'), 264, 8]),
            ]);
        rehash(&mut envelope);
        let artifact = MixedArtifact::from_value(envelope).unwrap();
        let native = ByteTokenizer::from_json_bytes(&native_json)
            .unwrap()
            .into_tok_env(None)
            .unwrap();
        let canonicalizer =
            MixedCanonicalizer::from_native_tokenizer_json(&native_json, &artifact, &permutation)
                .unwrap();
        let raw = canonicalizer.to_json().unwrap();
        let document: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(
            document["program"]["kind"],
            "deepseek-v41-split-bytelevel-bpe-v1"
        );
        let canonicalizer = MixedCanonicalizer::from_json_slice(&raw, &artifact).unwrap();

        for text in [
            "hello world",
            "0 1 12 123 1234 12345 123456 1234567",
            "{\"name\":\"value\",\"count\":12345}",
            "  spaces  \n\nnext\tline  x",
            "中文混合 English 1234",
            "日本語カタカナひらがな・中文",
            "!important #hash 'quote $dollar",
            "é e\u{301} Å A\u{30a}",
        ] {
            let native_bytes = text.as_bytes();
            let mixed = permutation.map_bytes(native_bytes);
            let actual = canonicalizer.tokenize_bytes_marker(&mixed).unwrap();
            assert_eq!(
                actual.token_ids,
                native.tokenize_bytes(native_bytes),
                "text: {text:?}"
            );
            assert_eq!(actual.num_fixed, 0);
        }
        for native_bytes in [b"\xffa".as_slice(), b"a\xc0\xaf", b"\xe2\x82"] {
            let mixed = permutation.map_bytes(native_bytes);
            let actual = canonicalizer.tokenize_bytes_marker(&mixed).unwrap();
            assert_eq!(
                actual.token_ids,
                native.tokenize_bytes(native_bytes),
                "native bytes: {native_bytes:?}"
            );
        }
    }
}

#[test]
fn canonicalizer_rejects_unsupported_components_and_bad_bindings() {
    let permutation = reverse();
    let (native_json, artifact, _) = fixture(&permutation);
    let canonicalizer =
        MixedCanonicalizer::from_native_tokenizer_json(&native_json, &artifact, &permutation)
            .unwrap();
    let raw = canonicalizer.to_json().unwrap();
    let mut document: Value = serde_json::from_slice(&raw).unwrap();

    let mut wrong_binding = document.clone();
    wrong_binding["binding"]["profile_id"] = json!("123e4567-e89b-42d3-a456-426614174001");
    assert!(MixedCanonicalizer::from_json_slice(
        &serde_json::to_vec(&wrong_binding).unwrap(),
        &artifact,
    )
    .is_err());

    document["program_sha256"] = json!("0".repeat(64));
    assert!(MixedCanonicalizer::from_json_slice(
        &serde_json::to_vec(&document).unwrap(),
        &artifact,
    )
    .is_err());

    for mutate in [
        (|value: &mut Value| value["normalizer"] = json!({"type": "Lowercase"})) as fn(&mut Value),
        (|value: &mut Value| value["pre_tokenizer"]["type"] = json!("Whitespace")),
        (|value: &mut Value| value["pre_tokenizer"]["add_prefix_space"] = json!(true)),
    ] {
        let mut native: Value = serde_json::from_slice(&native_json).unwrap();
        mutate(&mut native);
        assert!(MixedCanonicalizer::from_native_tokenizer_json(
            &serde_json::to_vec(&native).unwrap(),
            &artifact,
            &permutation,
        )
        .is_err());
    }

    let (_, wrong_artifact, _) = fixture(&identity());
    assert!(MixedCanonicalizer::from_json_slice(&raw, &wrong_artifact).is_err());
}

#[test]
#[ignore = "requires local Qwen3 native and mixed artifact paths"]
fn qwen3_components_match_native_hf_token_ids() {
    let native_json = std::fs::read(
        std::env::var_os("SCHEME3_QWEN_NATIVE_JSON").expect("SCHEME3_QWEN_NATIVE_JSON"),
    )
    .unwrap();
    let artifact = MixedArtifact::from_path(
        std::env::var_os("SCHEME3_QWEN_ARTIFACT").expect("SCHEME3_QWEN_ARTIFACT"),
    )
    .unwrap();
    let mapping: Value = serde_json::from_slice(
        &std::fs::read(
            std::env::var_os("SCHEME3_QWEN_PERMUTATION").expect("SCHEME3_QWEN_PERMUTATION"),
        )
        .unwrap(),
    )
    .unwrap();
    let table: [u8; 256] = BASE64
        .decode(mapping["table_base64"].as_str().unwrap())
        .unwrap()
        .try_into()
        .unwrap();
    let permutation = BytePermutation::new(table).unwrap();
    let native = artifact
        .bind_native_tokenizer_json(&native_json, &permutation)
        .unwrap()
        .canonical_native_env()
        .unwrap();
    let canonicalizer =
        MixedCanonicalizer::from_native_tokenizer_json(&native_json, &artifact, &permutation)
            .unwrap();
    let raw = canonicalizer.to_json().unwrap();
    let canonicalizer = MixedCanonicalizer::from_json_slice(&raw, &artifact).unwrap();
    let texts = [
        "",
        "hello world",
        "I'm you're they'll we'd it's",
        "{\"name\":\"value\",\"count\":12,\"ok\":true}",
        "  spaces  \n\nnext\tline  x",
        "中文混合 English 123",
        "é e\u{301} Å A\u{30a}",
        "각 한글 \u{1100}\u{1161}\u{11a8}",
        "a\u{301}\u{301}\u{300} blocked\u{5}\u{301}",
        "\u{2003}\u{3000}\u{2028}unicode whitespace",
    ];
    for text in texts {
        let native_bytes = text.as_bytes();
        let mixed = permutation.map_bytes(native_bytes);
        let actual = canonicalizer.tokenize_bytes_marker(&mixed).unwrap();
        assert_eq!(
            actual.token_ids,
            native.tokenize_bytes(native_bytes),
            "text: {text:?}"
        );
        assert_eq!(actual.num_fixed, 0);
    }
    for native_bytes in [
        b"\xffa".as_slice(),
        b"a\xc0\xaf",
        b"\xe2\x82",
        b"\xf0\x9f\x92",
        b"valid \xe2\x82\xac invalid \xed\xa0\x80 tail",
    ] {
        let mixed = permutation.map_bytes(native_bytes);
        let actual = canonicalizer.tokenize_bytes_marker(&mixed).unwrap();
        assert_eq!(
            actual.token_ids,
            native.tokenize_bytes(native_bytes),
            "native bytes: {native_bytes:?}"
        );
    }

    let trusted = artifact
        .bind_native_tokenizer_json(&native_json, &permutation)
        .unwrap()
        .with_lazy_canonicalizer(canonicalizer)
        .unwrap();
    for schema in [
        json!({
            "type": "object",
            "properties": {"name": {"type": "string", "maxLength": 12}},
            "required": ["name"],
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "properties": {"name": {"type": "string", "minLength": 1, "maxLength": 3}},
            "required": ["name"],
            "additionalProperties": false
        }),
        json!({
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["ok", "error"]},
                "count": {"type": "integer", "minimum": 0, "maximum": 10},
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "minLength": 1, "maxLength": 12},
                            "active": {"type": "boolean"}
                        },
                        "required": ["name", "active"],
                        "additionalProperties": false
                    },
                    "minItems": 1,
                    "maxItems": 2
                }
            },
            "required": ["status", "count", "items"],
            "additionalProperties": false
        }),
    ] {
        let started = std::time::Instant::now();
        let prepared = trusted
            .prepare_lazy_grammar(
                TopLevelGrammar::from_json_schema(schema),
                ParserLimits::default(),
            )
            .unwrap();
        let raw = prepared.export_deployment_json().unwrap();
        let document: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(document["format"], "llguidance-mixed-prepared-grammar-v2");
        assert!(document["guidance"].get("forced_state_map").is_none());
        eprintln!(
            "lazy Qwen3 schema: {} bytes in {:?}",
            raw.len(),
            started.elapsed()
        );
    }
}

#[test]
fn exact_v2_deploys_without_native_or_forced_map() {
    let permutation = reverse();
    let (native_json, artifact, native) = fixture(&permutation);
    let canonicalizer =
        MixedCanonicalizer::from_native_tokenizer_json(&native_json, &artifact, &permutation)
            .unwrap();
    let canonicalizer_json = canonicalizer.to_json().unwrap();
    let trusted = artifact
        .bind_native_tokenizer_json(&native_json, &permutation)
        .unwrap()
        .with_lazy_canonicalizer_json(&canonicalizer_json)
        .unwrap();
    let prepared = trusted
        .prepare_lazy_grammar(
            TopLevelGrammar::from_lark(r#"start: "ab" | "aaaa""#.to_string()),
            ParserLimits::default(),
        )
        .unwrap();
    let raw = prepared.export_deployment_json().unwrap();
    let document: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(document["format"], "llguidance-mixed-prepared-grammar-v2");
    assert_eq!(
        document["binding"]["canonicalizer_sha256"],
        canonicalizer.sha256()
    );
    assert!(document["guidance"].get("forced_state_map").is_none());
    assert!(document["guidance"]
        .get("collector_visited_states")
        .is_none());
    assert!(document["guidance"].get("collector_clone_pairs").is_none());

    let deployed = artifact
        .clone()
        .into_env_with_canonicalizer_json(&canonicalizer_json)
        .unwrap();
    assert!(deployed.is_canonical());
    assert_eq!(
        deployed.tokenize_bytes(&permutation.map_bytes(b"ababa")),
        native.tokenize_bytes(b"ababa")
    );
    let prepared = PreparedMixedGrammar::import_for_env(&raw, &deployed).unwrap();
    assert!(PreparedMixedGrammar::import_deployment_json(&raw, deployed.binding()).is_err());
    assert!(
        PreparedMixedGrammar::import_for_env(&raw, &artifact.clone().into_env().unwrap()).is_err()
    );
    let mut expected = trusted.create_matcher(prepared.clone()).unwrap();
    let mut matcher = deployed.create_deployed_matcher(prepared).unwrap();
    assert!(!matcher.is_error());
    for token in native.tokenize_bytes(b"aaaa") {
        let expected_mask = expected.compute_mask().unwrap();
        let actual_mask = matcher.compute_mask().unwrap();
        for id in 0..artifact.model_vocab_size() {
            assert_eq!(
                expected_mask.is_allowed(id),
                actual_mask.is_allowed(id),
                "mask mismatch at token {id}"
            );
        }
        assert_eq!(expected.compute_ff_tokens(), matcher.compute_ff_tokens());
        expected.consume_token(token).unwrap();
        matcher.consume_token(token).unwrap();
    }
    assert_eq!(
        expected.is_accepting().unwrap(),
        matcher.is_accepting().unwrap()
    );
}

#[test]
fn exact_v2_direct_special_uses_lazy_suffix_tokenization() {
    let permutation = reverse();
    let (native_json, artifact, native) = fixture(&permutation);
    let canonicalizer =
        MixedCanonicalizer::from_native_tokenizer_json(&native_json, &artifact, &permutation)
            .unwrap();
    let canonicalizer_json = canonicalizer.to_json().unwrap();
    let trusted = artifact
        .bind_native_tokenizer_json(&native_json, &permutation)
        .unwrap()
        .with_lazy_canonicalizer_json(&canonicalizer_json)
        .unwrap();
    let prepared = trusted
        .prepare_lazy_grammar(
            TopLevelGrammar::from_lark(r#"start: <[261]> "ab""#.to_string()),
            ParserLimits::default(),
        )
        .unwrap();
    let raw = prepared.export_deployment_json().unwrap();
    let document: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(document["format"], "llguidance-mixed-prepared-grammar-v2");
    assert!(document["guidance"].get("forced_state_map").is_none());
    assert!(!document["guidance"]["direct_state_map"]
        .as_array()
        .unwrap()
        .is_empty());

    let deployed = artifact
        .clone()
        .into_env_with_canonicalizer_json(&canonicalizer_json)
        .unwrap();
    let prepared = PreparedMixedGrammar::import_for_env(&raw, &deployed).unwrap();
    let mut expected = trusted.create_matcher(prepared.clone()).unwrap();
    let mut matcher = deployed.create_deployed_matcher(prepared).unwrap();
    let replay_ids = std::iter::once(261).chain(native.tokenize_bytes(b"ab"));
    for token in replay_ids {
        let expected_mask = expected.compute_mask().unwrap();
        let actual_mask = matcher.compute_mask().unwrap();
        for id in 0..artifact.model_vocab_size() {
            assert_eq!(
                expected_mask.is_allowed(id),
                actual_mask.is_allowed(id),
                "mask mismatch at token {id}"
            );
        }
        assert!(actual_mask.is_allowed(token));
        assert_eq!(expected.compute_ff_tokens(), matcher.compute_ff_tokens());
        expected.consume_token(token).unwrap();
        matcher.consume_token(token).unwrap();
    }
    assert!(expected.is_accepting().unwrap());
    assert!(matcher.is_accepting().unwrap());
}
