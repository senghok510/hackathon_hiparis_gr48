Family **A** is random metadata-like stuff (length, word variety); some statistics regarding punctuation; some statistics regarding negation and interruption (overlaps with groups F and G!)

Family **B** is the statistics of the NRC VAD vocabulary, calculated over the entire string. The NRC VAD is a vocabulary which maps English words (not all of them) as well as some bigrams (pairs of adjacent words) to a 3-component vector (Valence, Arousal, Dominance) with values on the \[-1, 1\] interval. All the appropriate words are passed through the NRC VAD vocabulary, and the resulting mean, median, min, max, etc are calculated. **Detailed explanation to recreate exact values:** [Recreating the NRC VAD features](Recreating%20the%20NRC%20VAD%20features.md?fileId=421)

Family **D** is the 50 coordinates of the GloVe embeddings, averaged across all the words. More details on reproducing (including translation) in [Recreating the GloVe features](https://hub.nucrow.me/apps/collectives/Hackathon-1/Recreating-the-GloVe-features-616).

Family **E** is absent in the original dataset. We will add it. It should represent our own manually made vector embeddings of the words (as well as bigrams!) made using TF-IDF + SVD. Quote: *“Fit a word TF-IDF vectorizer (1–2 grams, up to 30,000 terms, min_df=3, max_df=0.98, lowercase, sublinear TF, default smoothed IDF/L2) and 64D TruncatedSVD (5 iterations, seed 2026) on pooled TRAIN text_en only”*

Familiy **F** consists of two VERY DISTINCT parts, which we shall call **F1** and **F2**.  
**F1** contains occurence fractions of several word types, pre-determined by the dataset authors. For example, pronoun words, words about certainty or uncertainty, positive framing words, etc. Importantly, these features **are not easily reproducible**, since we don’t know the exact sets of trigger words used by the dataset authors.  
**F2** contains various extra weird features which are hard to summarize. Things like total length of in-parantheses content, amount of words that are longer than 9 letters, whether the string ends in a `?`, whether the sentence has a `?` near the beginning, and so on.

Family **G** effectively has the same content as **F1** (fractions of some thematic word types), but for French texts it uses translation to English instead of native word recognition. It also has some additional categories (of similar semantic-based word group fractions) like gratitude.

Family **H** has a lot of fairly random context-dependent features, such as arousal/valence values after negation words, run lengths of consecutive words with similar properties, amount of words with extreme-valence and high-arousal, etc. These might be somewhat too arbitrary and useless on their own, but they serve as possible inspiration for **procedurally constructing related presence features using random forests** or similar.

Family **I** is also TF-IDF vectorizations, also absent in the original dataset. Unlike family E, this family uses character-based rather than word-based TF-IDF, with 3-grams to 5-grams. Quote:  
*”Fit a character TF-IDF vectorizer (3–5 grams, up to 50,000 terms, min_df=4, max_df=0.98, lowercase, Unicode accent stripping, sublinear TF, default smoothed IDF/L2) and 64D TruncatedSVD (5 iterations, seed 2026) on pooled TRAIN text_en only”*