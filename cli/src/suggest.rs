//! Nearest-command suggestions for typos.
//!
//! A shell user typing `serch docs '...'` should be told about `search`
//! instead of only "unknown command". The distance is Optimal String
//! Alignment (Damerau-Levenshtein restricted to adjacent transpositions),
//! which covers the "swapped two letters" case that plain Levenshtein misses.

/// Damerau-Levenshtein (OSA) edit distance.
pub fn distance(left: &str, right: &str) -> usize {
    let left: Vec<char> = left.chars().collect();
    let right: Vec<char> = right.chars().collect();
    let mut table = vec![vec![0usize; right.len() + 1]; left.len() + 1];
    for (i, row) in table.iter_mut().enumerate() {
        row[0] = i;
    }
    let first_row = &mut table[0];
    for (j, cell) in first_row.iter_mut().enumerate() {
        *cell = j;
    }
    for i in 1..=left.len() {
        for j in 1..=right.len() {
            let cost = usize::from(left[i - 1] != right[j - 1]);
            let mut best = (table[i - 1][j] + 1)
                .min(table[i][j - 1] + 1)
                .min(table[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && left[i - 1] == right[j - 2] && left[i - 2] == right[j - 1] {
                best = best.min(table[i - 2][j - 2] + 1);
            }
            table[i][j] = best;
        }
    }
    table[left.len()][right.len()]
}

/// Closest candidate within a typo-sized budget (≤2 edits). Ties keep the
/// earlier candidate, so the command table order decides.
pub fn closest<'a, I>(input: &str, candidates: I) -> Option<&'a str>
where
    I: IntoIterator<Item = &'a str>,
{
    let mut best: Option<(usize, &'a str)> = None;
    for candidate in candidates {
        let score = distance(input, candidate);
        if score == 0 || score > 2 {
            continue;
        }
        if best.is_none_or(|(current, _)| score < current) {
            best = Some((score, candidate));
        }
    }
    best.map(|(_, name)| name)
}

#[cfg(test)]
mod tests {
    use super::{closest, distance};

    #[test]
    fn measures_typos() {
        assert_eq!(distance("search", "serch"), 1);
        assert_eq!(distance("search", "seach"), 1);
        assert_eq!(distance("count", "count"), 0);
    }

    #[test]
    fn suggests_nearest_command() {
        let names = ["create", "search", "delete", "count"];
        assert_eq!(closest("serch", names), Some("search"));
        assert_eq!(closest("craete", names), Some("create"));
        assert_eq!(closest("zzzzzz", names), None);
    }
}
