use crate::TokenizerData;
use std::{collections::HashMap, sync::Arc};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("tokenizer has no vocabulary")]
    EmptyVocabulary,
    #[error("tokenizer did not find an unknown token")]
    MissingUnknownToken,
}

#[derive(Clone)]
pub struct Tokenizer {
    tokens: Arc<Vec<String>>,
    vocabulary: Arc<HashMap<String, u32>>,
    merges: Arc<HashMap<(String, String), usize>>,
    special_tokens: Arc<Vec<(String, u32)>>,
    unknown: u32,
    bos: Option<u32>,
    eos: Option<u32>,
    byte_decode: Arc<HashMap<char, u8>>,
    sentencepiece: bool,
}

impl Tokenizer {
    pub fn new(data: &TokenizerData) -> Result<Self, TokenizerError> {
        if data.tokens.is_empty() {
            return Err(TokenizerError::EmptyVocabulary);
        }
        let vocabulary = data
            .tokens
            .iter()
            .enumerate()
            .map(|(id, token)| (token.clone(), id as u32))
            .collect::<HashMap<_, _>>();
        let merges = data
            .merges
            .iter()
            .enumerate()
            .filter_map(|(rank, merge)| {
                let (left, right) = merge.split_once(' ')?;
                Some(((left.to_owned(), right.to_owned()), rank))
            })
            .collect::<HashMap<_, _>>();
        let special_tokens = data
            .tokens
            .iter()
            .filter(|token| token.starts_with("<|") && token.ends_with("|>"))
            .filter_map(|token| vocabulary.get(token).copied().map(|id| (token.clone(), id)))
            .collect::<Vec<_>>();
        let unknown = vocabulary
            .get("<unk>")
            .copied()
            .or_else(|| vocabulary.get("<|endoftext|>").copied())
            .ok_or(TokenizerError::MissingUnknownToken)?;
        let (_, byte_decode) = byte_encoder();
        Ok(Self {
            tokens: Arc::new(data.tokens.clone()),
            vocabulary: Arc::new(vocabulary),
            merges: Arc::new(merges),
            special_tokens: Arc::new(special_tokens),
            unknown,
            bos: data.bos_token_id,
            eos: data.eos_token_id,
            byte_decode: Arc::new(byte_decode),
            sentencepiece: !data.model.eq_ignore_ascii_case("gpt2"),
        })
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut output = Vec::new();
        if add_bos && let Some(bos) = self.bos {
            output.push(bos);
        }
        if self.sentencepiece {
            output.extend(self.encode_sentencepiece(text));
            return output;
        }
        let mut cursor = 0;
        while cursor < text.len() {
            if let Some((token, id)) = self.special_at(text, cursor) {
                output.push(id);
                cursor += token.len();
                continue;
            }
            let next = self
                .special_tokens
                .iter()
                .filter_map(|(token, _)| text[cursor..].find(token).map(|offset| cursor + offset))
                .min()
                .unwrap_or(text.len());
            if next > cursor {
                output.extend(self.encode_segment(&text[cursor..next]));
            }
            cursor = next;
        }
        output
    }

    pub fn decode_token(&self, id: u32) -> String {
        let Some(token) = self.tokens.get(id as usize) else {
            return String::new();
        };
        if self
            .special_tokens
            .iter()
            .any(|(_, special_id)| *special_id == id)
        {
            return token.clone();
        }
        if self.sentencepiece {
            return token
                .strip_prefix('▁')
                .map_or_else(|| token.clone(), |value| format!(" {value}"));
        }
        let mut bytes = Vec::with_capacity(token.len());
        let chars = token.chars().collect::<Vec<_>>();
        let mut index = 0;
        while index < chars.len() {
            let character = chars[index];
            if index + 5 < chars.len()
                && character == '<'
                && chars[index + 1] == '0'
                && chars[index + 2] == 'x'
                && chars[index + 5] == '>'
            {
                let hex = [chars[index + 3], chars[index + 4]]
                    .iter()
                    .collect::<String>();
                if let Ok(byte) = u8::from_str_radix(&hex, 16) {
                    bytes.push(byte);
                    index += 6;
                    continue;
                }
            }
            if let Some(byte) = self.byte_decode.get(&character) {
                bytes.push(*byte);
            } else {
                bytes.extend(character.to_string().as_bytes());
            }
            index += 1;
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn eos(&self) -> Option<u32> {
        self.eos
    }

    pub fn has_token(&self, token: &str) -> bool {
        self.vocabulary.contains_key(token)
    }

    fn encode_segment(&self, text: &str) -> Vec<u32> {
        let (encoder, _) = byte_encoder();
        let mut symbols = text
            .as_bytes()
            .iter()
            .filter_map(|byte| {
                encoder
                    .get(byte)
                    .copied()
                    .map(|character| character.to_string())
            })
            .collect::<Vec<_>>();
        loop {
            let mut best = None;
            for (index, pair) in symbols.windows(2).enumerate() {
                if let Some(rank) = self.merges.get(&(pair[0].clone(), pair[1].clone()))
                    && best.map(|(_, current)| *rank < current).unwrap_or(true)
                {
                    best = Some((index, *rank));
                }
            }
            let Some((index, _)) = best else {
                break;
            };
            let merged = format!("{}{}", symbols[index], symbols[index + 1]);
            symbols.splice(index..=index + 1, [merged]);
        }
        symbols
            .into_iter()
            .map(|symbol| {
                self.vocabulary
                    .get(&symbol)
                    .copied()
                    .unwrap_or(self.unknown)
            })
            .collect()
    }

    fn encode_sentencepiece(&self, text: &str) -> Vec<u32> {
        let normalized = format!("▁{}", text.replace(' ', "▁"));
        let chars = normalized.chars().collect::<Vec<_>>();
        let mut output = Vec::new();
        let mut cursor = 0;
        while cursor < chars.len() {
            let mut match_id = None;
            let mut match_length = 0;
            for end in (cursor + 1)..=chars.len() {
                let candidate = chars[cursor..end].iter().collect::<String>();
                if let Some(id) = self.vocabulary.get(&candidate)
                    && end - cursor >= match_length
                {
                    match_id = Some(*id);
                    match_length = end - cursor;
                }
            }
            if let Some(id) = match_id {
                output.push(id);
                cursor += match_length;
            } else {
                output.push(self.unknown);
                cursor += 1;
            }
        }
        output
    }

    fn special_at(&self, text: &str, cursor: usize) -> Option<(&str, u32)> {
        self.special_tokens
            .iter()
            .find(|(token, _)| text[cursor..].starts_with(token))
            .map(|(token, id)| (token.as_str(), *id))
    }
}

fn byte_encoder() -> (HashMap<u8, char>, HashMap<char, u8>) {
    let mut bytes = Vec::new();
    bytes.extend(33..=126);
    bytes.extend(161..=172);
    bytes.extend(174..=255);
    let mut encoder = HashMap::new();
    let mut decoder = HashMap::new();
    let mut extra = 0u32;
    for byte in 0..=255u8 {
        let character = if bytes.contains(&byte) {
            char::from(byte)
        } else {
            let value = 256 + extra;
            extra += 1;
            char::from_u32(value).expect("byte encoder character is valid")
        };
        encoder.insert(byte, character);
        decoder.insert(character, byte);
    }
    (encoder, decoder)
}

#[cfg(test)]
mod tests {
    use super::Tokenizer;
    use crate::TokenizerData;

    fn tokenizer(tokens: &[&str], merges: &[&str]) -> Tokenizer {
        Tokenizer::new(&TokenizerData {
            model: "gpt2".into(),
            tokens: tokens.iter().map(|token| (*token).into()).collect(),
            merges: merges.iter().map(|merge| (*merge).into()).collect(),
            bos_token_id: Some(0),
            eos_token_id: Some(1),
        })
        .unwrap()
    }

    #[test]
    fn encodes_merge_and_decodes_byte_tokens() {
        let tokenizer = tokenizer(&["<unk>", "<|eos|>", "h", "i", "hi"], &["h i"]);
        assert_eq!(tokenizer.encode("hi", false), vec![4]);
        assert_eq!(tokenizer.decode_token(4), "hi");
    }

    #[test]
    fn preserves_special_tokens_and_bos() {
        let tokenizer = tokenizer(&["<unk>", "<|eos|>", "<|im_start|>", "h"], &[]);
        assert_eq!(tokenizer.encode("<|im_start|>h", true), vec![0, 2, 3]);
        assert_eq!(tokenizer.decode_token(2), "<|im_start|>");
    }

    #[test]
    fn handles_sentencepiece_tokens() {
        let tokenizer = Tokenizer::new(&TokenizerData {
            model: "llama".into(),
            tokens: vec!["<unk>".into(), "▁hello".into(), "▁world".into()],
            merges: Vec::new(),
            bos_token_id: None,
            eos_token_id: None,
        })
        .unwrap();
        assert_eq!(tokenizer.encode("hello world", false), vec![1, 2]);
        assert_eq!(tokenizer.decode_token(1), " hello");
    }
}
