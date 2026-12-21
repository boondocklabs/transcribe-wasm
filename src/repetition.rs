// Catch runaway single-token decoding without rejecting ordinary repeated words.
pub fn stuck(text: &str) -> bool {
    let mut chars = text.chars().filter(|c| !c.is_whitespace());
    let Some(first) = chars.next() else {
        return false;
    };
    let mut count = 1;
    let mut punctuation = 0;
    for ch in chars {
        if ch == first {
            count += 1;
        } else if ch.is_ascii_punctuation() {
            punctuation += 1;
        } else {
            return false;
        }
    }
    count >= 24 || punctuation >= 48
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn catches_phone_output() {
        assert!(stuck(&"T. ".repeat(80)));
        assert!(stuck(&format!("T{}", ".".repeat(150))));
    }

    #[test]
    fn keeps_normal_repetition() {
        assert!(!stuck("T. T. T. Testing one, two."));
        assert!(!stuck("No no no no no"));
        assert!(!stuck("..."));
        assert!(!stuck(""));
    }
}
