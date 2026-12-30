"""Local movie recommender with four tabs: context, collaborative filtering,
keyword matching and semantic search.

    .venv/bin/streamlit run app.py
"""

from collections import Counter, defaultdict
from contextlib import closing
from html import escape
import os
from pathlib import Path
import re
import sqlite3

import streamlit as st

from recommender import hybrid, keywords, rec_eval, search_eval
from recommender.neighbours import closest, recommend
from recommender.popularity import LIKED

# LIGHT=1 is for the hosted demo: one model and one chunk size, so it needs less memory.
LIGHT = os.environ.get("LIGHT") == "1"
# Measured with every model, on the 24 searches: see docs/EVALUATION.md.
RECORDED = """
| Method | MRR | In the top 5 |
|---|---|---|
| Hybrid | 0.41 | 13 of 24 |
| Keyword matching | 0.31 | 9 of 24 |
| Chunks, 200 words | 0.24 | 9 of 24 |
| MiniLM, one embedding per film | 0.24 | 7 of 24 |
| Chunks, 300 words | 0.20 | 10 of 24 |
| bge, one embedding per film | 0.19 | 7 of 24 |
| Chunks, 100 words | 0.15 | 7 of 24 |
"""
DATA = Path(__file__).resolve().parent / "data/local"
DATABASE = DATA / "movielens_sample_10k.sqlite"
PICKS = 5
YOU = "you"  # Cannot clash with the numeric user IDs.
PER_ROW = 5
STARTERS = 15
NEIGHBOURS = 50  # Default k, the best of the values tested: see docs/EVALUATION.md.
K_CHOICES = [1, 5, 10, 50, 100, 500]
GROUPS = {  # Side tabs under their headings, in the order shown.
    "": ["Context"],
    "Search": ["Keyword matching", "Semantic search: one embedding per film",
               "Semantic search: chunk embeddings", "Hybrid search"],
    "Recommendation": ["Collaborative filtering: similar people",
                       "Collaborative filtering: matrix factorisation"],
}
TABS = [name for names in GROUPS.values() for name in names]
MODEL = "bge"
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
COLOURS = {  # Poster stand-ins, coloured by a film's first listed genre.
    "Action": "#8E2C2C", "Adventure": "#1F6F5C", "Animation": "#6B3FA0",
    "Children": "#B0662B", "Comedy": "#9C7A12", "Crime": "#37474F",
    "Documentary": "#4E6B2F", "Drama": "#274C77", "Fantasy": "#5B2C6F",
    "Horror": "#5C0F14", "Mystery": "#2C3E66", "Romance": "#8B2F5A",
    "Sci-Fi": "#0F5E78", "Thriller": "#4A2545", "Western": "#7A4A1E",
}
STYLE = """
<style>
.block-container {max-width: 1150px; padding-top: 2.5rem;}
.poster {height: 190px; border-radius: 12px; padding: 14px; display: flex;
         flex-direction: column; justify-content: space-between; color: #fff;
         box-shadow: 0 6px 18px rgba(0,0,0,.35); margin-bottom: 8px;}
.poster .top {display: flex; justify-content: space-between; font-size: .75rem; opacity: .8;}
.poster .name {font-size: 1.05rem; font-weight: 700; line-height: 1.25;
               display: -webkit-box; -webkit-line-clamp: 4; -webkit-box-orient: vertical;
               overflow: hidden;}
.poster .genres {font-size: .72rem; opacity: .75; margin-top: 6px;}
.why {font-size: .8rem; opacity: .75; min-height: 2.6em; margin-bottom: 14px;}
.bar {height: 4px; border-radius: 2px; background: rgba(255,255,255,.12); margin-bottom: 5px;}
.bar div {height: 4px; border-radius: 2px; background: #E5484D;}
[data-testid="stSidebar"] button {justify-content: flex-start; padding: .7rem 1rem;
    border-radius: 8px;}
[data-testid="stSidebar"] button div, [data-testid="stSidebar"] button p {
    text-align: left; justify-content: flex-start;}
</style>
"""


def split_title(raw: str) -> tuple[str, str]:
    """'Matrix, The (1999)' becomes ('The Matrix', '1999')."""
    found = re.match(r"^(.*?)\s*\((\d{4})\)\s*$", raw.strip())
    name, year = found.groups() if found else (raw.strip(), "")
    name = re.sub(r"\s*\(.*\)$", "", name) or name  # drop alternative titles
    moved = re.match(r"^(.*), (The|A|An)$", name)
    return (f"{moved[2]} {moved[1]}" if moved else name), year


@st.cache_resource(show_spinner="Loading ratings...")
def load():
    with closing(sqlite3.connect(DATABASE.as_uri() + "?mode=ro", uri=True)) as db:
        liked = defaultdict(set)
        for user, film in db.execute(
                "SELECT user_id, movie_id FROM ratings WHERE rating >= ?", (LIKED,)):
            liked[user].add(film)
        films = {
            film: (*split_title(title), [g for g in genres.split("|") if g in COLOURS])
            for film, title, genres in db.execute("SELECT movie_id, title, genres FROM movies")}
    counts = Counter(film for chosen in liked.values() for film in chosen)
    popular = sorted(counts, key=lambda film: (-counts[film], film))
    return dict(liked), films, counts, popular


def poster(film: int, corner: str = "") -> str:
    name, year, genres = films[film]
    colour = COLOURS.get(genres[0] if genres else "", "#333A45")
    return (f'<div class="poster" style="background:linear-gradient(160deg,{colour},#12141A)">'
            f'<div class="top"><span>{year}</span><span>{corner}</span></div>'
            f'<div><div class="name">{escape(name)}</div>'
            f'<div class="genres">{" · ".join(genres[:3])}</div></div></div>')


def grid(items: list, draw) -> None:
    for start in range(0, len(items), PER_ROW):
        for column, (place, item) in zip(
                st.columns(PER_ROW), enumerate(items[start:start + PER_ROW], start + 1)):
            with column:
                draw(place, item)


def toggle(film: int) -> None:
    chosen = st.session_state.picks
    st.session_state.picks = (
        [f for f in chosen if f != film] if film in chosen else chosen + [film])


def starter(_, film: int) -> None:
    chosen = film in st.session_state.picks
    st.markdown(poster(film, "✓" if chosen else ""), unsafe_allow_html=True)
    st.button("Picked" if chosen else "I like this", key=f"pick-{film}",
              type="primary" if chosen else "secondary",
              on_click=toggle, args=(film,), width="stretch")


def card(place: int, film: int, reason: str, share: float | None) -> None:
    bar = "" if share is None else f'<div class="bar"><div style="width:{share:.0%}"></div></div>'
    st.markdown(poster(film, f"#{place}") + bar + f'<div class="why">{reason}</div>',
                unsafe_allow_html=True)


def label(film: int) -> str:
    return f"{films[film][0]} ({films[film][1]})"


def explain(*points: str) -> None:
    """The concept, below what the tab shows."""
    st.divider()
    st.subheader("How it works")
    st.markdown("\n".join(f"- {point}" for point in points))


def context_tab() -> None:
    st.subheader("The problem")
    st.markdown("There are far more films than anyone can look through. We want to help "
                "someone find a film they will enjoy, whether or not they know what they want.")
    st.subheader("The data")
    st.markdown(
        "- **Ratings:** MovieLens 32M from GroupLens. 32 million ratings, about 200,000 "
        "people, about 84,000 rated films, 1995 to 2023.\n"
        "- **What this app uses:** a sample of 10,000 people, about 1.55 million ratings.\n"
        "- **Likes:** a rating of 4 stars or more.\n"
        "- **Descriptions:** about 9,200 films, from Wikipedia and an earlier film database. "
        "Films released after 2018 have none.")
    st.subheader("What makes it hard")
    st.markdown(
        "- **Mostly blank:** each person has rated a tiny share of the films.\n"
        "- **New people:** with no ratings, we know nothing about their taste.\n"
        "- **Words differ:** people describe a film differently from how it is written up.")
    st.subheader("What each tab shows")
    st.markdown(
        "| Tab | Input | Output |\n|---|---|---|\n"
        "| **Search** | | |\n"
        "| Keyword matching | A description | Films whose text has your words |\n"
        "| Semantic search: one embedding per film | A description | Films whose meaning is closest |\n"
        "| Semantic search: chunk embeddings | A description | The closest passage in each film |\n"
        "| Hybrid search | A description | Words and meaning combined |\n"
        "| **Recommendation** | | |\n"
        "| Collaborative filtering: similar people | 5 films you like | Films that similar people liked |\n"
        "| Collaborative filtering: matrix factorisation | 5 films you like | Films that fit your learned taste |")


def calculation(picks: set, matches: list, films_shown: list) -> None:
    """The numbers behind this list. matches holds (similarity, user), closest first."""
    st.subheader("The calculation")
    st.markdown("**Step 1. How similar is each person to you?** "
                "Similarity = films you both like ÷ films either of you likes.")
    rows = ["| Person | Both like | Either likes | Similarity |", "|---|---|---|---|"]
    for place, (score, user) in enumerate(matches[:5], 1):
        rows.append(f"| {place} | {len(picks & liked[user])} | {len(picks | liked[user])} "
                    f"| {score:.3f} |")
    st.markdown("\n".join(rows))
    st.caption(f"The closest {min(5, len(matches))} of the {len(matches)} people used.")

    st.markdown("**Step 2. Score each film you have not picked.** "
                "Score = the similarities of the people who liked it, added up. "
                "The highest score comes first.")
    rows = ["| Rank | Film | Liked by | Score |", "|---|---|---|---|"]
    for place, film in enumerate(films_shown, 1):
        votes = [score for score, user in matches if film in liked[user]]
        rows.append(f"| {place} | {label(film).replace('|', '/')} | {len(votes)} "
                    f"| {sum(votes):.3f} |")
    st.markdown("\n".join(rows))
    st.caption("A film liked by fewer people can rank higher if they are closer to you.")


def picker() -> None:
    st.markdown(f"Pick at least {PICKS} films you like to get recommendations.")
    st.multiselect("Search", [f for f in popular if counts[f] >= 20], key="picks",
                   format_func=label, label_visibility="collapsed",
                   placeholder="Type a title, or click films below")


def starters() -> None:
    """Popular films to click, until enough are picked."""
    picked = len(set(st.session_state.picks))
    st.progress(picked / PICKS, text=f"{picked} of {PICKS} picked")
    grid(popular[:STARTERS], starter)


@st.cache_resource(show_spinner="Learning from the ratings (a few seconds)...")
def load_factors():
    from recommender.factorise import Model

    return Model(liked)


def factor_recommend() -> None:
    from recommender import factorise

    picker()
    picks = set(st.session_state.picks)
    if len(picks) < PICKS:
        starters()
    else:
        st.button("Choose again", on_click=lambda: st.session_state.update(picks=[]))
        found = load_factors().recommend(picks, picks)
        scores = dict(found)
        st.subheader("Your recommendations")

        def mine(place, film):
            card(place, film, f"Match score {scores[film]:.2f}", None)

        grid([film for film, _ in found], mine)
    st.divider()
    st.subheader("What is matrix factorisation?")
    st.markdown(
        "Picture a huge table with a row for each person and a column for each film, mostly "
        f"blank. We learn a short list of **{factorise.FACTORS} numbers** for every person "
        "and every film, so that multiplying the two lists together is high where that "
        "person liked that film. The same sum then fills in the blanks.")
    st.code("score = your numbers  x  the film's numbers  (multiplied pair by pair, then added)",
            language=None)
    st.markdown(
        "- **Like embeddings,** but learned from who liked what, not from any text.\n"
        "- **The numbers have no names.** They may stand for things like tone or era, but "
        "nothing says which.\n"
        "- **Versus similar people:** it can connect you to a film even when your closest "
        "people have not liked it.\n"
        "- **Your picks** are turned into numbers on the spot; the films' numbers stay as "
        "learned.\n"
        "- **Weakness:** it is harder to explain why a film was suggested, and it still "
        "cannot suggest a film nobody has liked.")


def factor_tab() -> None:
    st.subheader("Collaborative filtering: matrix factorisation")
    recommend_part, eval_part = st.tabs(["Recommend", "Evaluations"])
    with recommend_part:
        factor_recommend()
    with eval_part:
        recommender_evaluations()


@st.cache_data(show_spinner="Scoring the recommenders on past ratings...")
def recommender_scores() -> tuple:
    with closing(sqlite3.connect(DATABASE.as_uri() + "?mode=ro", uri=True)) as db:
        return rec_eval.evaluate(*rec_eval.split(db))


def recommender_evaluations() -> None:
    st.markdown(
        "#### Are these recommendations any good?\n"
        "We cannot ask people, so we **replay the past**. Each method sees only ratings from "
        "before a cut-off date and suggests 10 films to each user. We then check which of "
        "those films the user **went on to like**.")
    st.markdown("#### How it was built")
    st.markdown(
        "1. **Cut the timeline.** Each method sees only ratings before a date in 2018.\n"
        "2. **Pick the users:** people who had liked films before that date and liked more "
        "after it.\n"
        "3. **Recommend 10 films** to each: popular films, 5, 50 or 500 similar people, and "
        "matrix factorisation. It uses the same logic as the Recommend tabs.\n"
        "4. **Compare** each list with what the person went on to like, and average.")
    st.markdown("#### Why it is built this way")
    st.markdown(
        "- **More than one number.** Hit rate only asks whether *any* of the 10 was liked. "
        "NDCG also checks whether the good ones were near the top.\n"
        "- **Accuracy is not everything.** *Different films shown* catches a method that "
        "offers everyone the same titles.\n"
        "- **A bar for what comes next.** A new method has to beat these numbers to be worth "
        "adding.\n"
        "- **No peeking at the future.** Splitting ratings at random would let a method "
        "learn from later ones and look better than it is.")
    if st.button("Run the scoreboard (about 30 seconds)", type="primary"):
        st.session_state.scored = True
    if not st.session_state.get("scored"):
        return
    users, results = recommender_scores()
    st.markdown(f"**Scores for {users} returning users**")
    rows = ["| Method | Hit rate | Recall | NDCG | Different films shown |",
            "|---|---|---|---|---|"]
    for method, scores in results.items():
        name = {0: "Popular films", "mf": "Matrix factorisation"}.get(
            method, f"{method} similar people")
        rows.append(f"| {name} | {scores['hit_rate']:.1%} | {scores['recall']:.3f} | "
                    f"**{scores['ndcg']:.3f}** | {scores['films_shown']:,} |")
    st.markdown("\n".join(rows))
    st.markdown(
        "- **Hit rate:** share of users who liked at least one of the 10.\n"
        "- **Recall:** of all the films a user went on to like, the share that was in the 10.\n"
        "- **NDCG:** like recall, but films nearer the top count for more. 0 to 1.\n"
        "- **Different films shown:** variety across all users. A low number means everyone "
        "is offered much the same films.")
    st.caption("Higher is better for the first three. These are validation figures on a "
               "10,000-user sample; the final test period has not been scored. A film not "
               "rated later may still have been a good suggestion.")


def collaborative_tab() -> None:
    st.subheader("Collaborative filtering: similar people")
    recommend_part, eval_part = st.tabs(["Recommend", "Evaluations"])
    with recommend_part:
        collaborative_recommend()
    with eval_part:
        recommender_evaluations()


def collaborative_recommend() -> None:
    picker()
    k = st.select_slider("K: how many similar people to ask", K_CHOICES, key="k")
    picks = set(st.session_state.picks)
    if len(picks) < PICKS:
        starters()
    else:
        st.button("Choose again", on_click=lambda: st.session_state.update(picks=[]))
        everyone = {**liked, YOU: picks}
        matches = closest(YOU, everyone, k)
        neighbours = [user for _, user in matches]
        st.subheader("Your recommendations")

        def mine(place, film):
            found = sum(film in liked[user] for user in neighbours)
            reason = (f"Liked by {found} of {len(neighbours)} similar people" if found
                      else "Popular pick")
            card(place, film, reason, found / len(neighbours) if found else None)

        found_films = recommend(YOU, everyone, picks, popular, k)
        grid(found_films, mine)
        calculation(picks, matches, found_films)
    explain(
        "It uses only **who liked what**. It never reads about the films.",
        f"It finds the **K people** whose likes overlap yours the most. K is {k} now.",
        "A small K follows a few close matches, so it can be quirky. A large K drifts "
        f"towards what is popular. {NEIGHBOURS} did best in our test.",
        "Overlap is the films you both like, divided by the films either of you likes.",
        "It suggests what they liked and you have not picked. Closer people count for more.",
        "**Weakness:** it needs your likes first, and it cannot suggest a film nobody has "
        "liked. This is the **cold start** problem.")


@st.cache_resource(show_spinner="Loading the film descriptions...")
def load_texts():
    source = (DATA / "descriptions.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(source, uri=True)) as db:
        stories = {film: (text, page) for film, text, page in db.execute(
            "SELECT movie_id, text, source_page FROM descriptions")}
    index, described = keywords.film_index(DATA)
    return stories, index, described


@st.cache_resource(show_spinner="Loading the search model...")
def load_model(name: str = MODEL):
    """Imported here so the other tabs work without the search libraries."""
    import numpy as np
    from recommender import search

    model_name, prefix = search.MODELS[name]
    stored = np.load(search.vectors_file(name))
    if name == MODEL:
        from recommender.encoder import Encoder

        model = Encoder(local_files_only=not LIGHT)  # a new server has to download it
    else:  # the second model is only compared on your own computer
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name, local_files_only=True)
    return search.nearest, model, prefix, stored["vectors"], stored["ids"]


def ask() -> str:
    """One search box, kept when you switch between the two search tabs."""
    return st.text_input("Describe a film", key="query",
                         placeholder="a space story about a father and daughter").strip()


def result(place: int, film: int, stories: dict, note: str = "") -> None:
    text, page = stories[film]
    with st.container(border=True):
        title, year, genres = films[film]
        st.markdown(f"**{place}. {title}** ({year})")
        st.caption(" · ".join(genres[:3]))
        if note:
            st.markdown(note)
        st.text(text[:220].rsplit(" ", 1)[0] + "…")
        st.caption(f"[Source]({page})")


HYBRID_CHUNK = 200  # The best chunk size in the test: see docs/EVALUATION.md.


def ranking(method: str, query: str) -> list:
    """Every film the method can return, best first."""
    if method == "keyword":
        return keywords.search(query, load_texts()[1], counts, None)
    if method == "hybrid":
        return hybrid.fuse(ranking("keyword", query), ranking(f"chunk{HYBRID_CHUNK}", query))
    if method.startswith("chunk"):
        from recommender import chunks

        _, model, prefix, _, _ = load_model(chunks.MODEL)
        ids, _, vectors = load_chunks(int(method.removeprefix("chunk")))
        wanted = model.encode(prefix + query, normalize_embeddings=True)
        return chunks.best_per_film(wanted, vectors, ids)
    nearest, model, prefix, vectors, ids = load_model(method)
    wanted = model.encode(prefix + query, normalize_embeddings=True)
    return nearest(wanted, vectors, ids, len(ids))


@st.cache_data(show_spinner=False)
def rank_for(method: str, query: str, film: int) -> int | None:
    """Where the right film lands among all described films."""
    return search_eval.rank_of(film, ranking(method, query))


@st.cache_data(show_spinner=False)
def described_titles() -> dict:
    """Database title to film ID, for films that can be searched."""
    described = load_texts()[2]
    with closing(sqlite3.connect(DATABASE.as_uri() + "?mode=ro", uri=True)) as db:
        return {title: film for film, title in db.execute(
            "SELECT movie_id, title FROM movies ORDER BY title") if film in described}


COMPARING = {
    "keyword": "**Here:** this is the simple method, and the score to beat. Anything more "
               "clever has to do better than this to be worth its cost.",
    "semantic": "**Here:** two embedding models sit beside keyword matching. The question "
                "is whether searching by meaning beats searching for words.",
    "chunking": "**Here:** the same model (bge) with and without chunking, at three chunk "
                "sizes, so the only thing that changes is how the text is cut.",
    "hybrid": "**Here:** the combined list beside its two ingredients. Combining is only "
              "worth it if it beats both.",
}


def add_form(key: str, titles: dict) -> None:
    with st.form(f"add-{key}", clear_on_submit=False):
        st.markdown("**Add your own search.** Describe a film as you would to a friend "
                    "who has forgotten its name. Films after 2018 are not available.")
        query = st.text_input("Describe the film, without words from its title",
                              key=f"new-query-{key}")
        title = st.selectbox("Which film do you mean?", list(titles), index=None,
                             key=f"new-film-{key}", placeholder="Type a title")
        if st.form_submit_button("Add", type="primary"):
            problem = "Choose the film." if title is None else search_eval.add_query(query, title)
            if problem:
                st.warning(problem)
            else:
                st.success("Added. It is scored below.")


def evaluations(key: str, methods: dict) -> None:
    """The test searches, their scores, and a form to add more. methods: name to label."""
    st.markdown(
        "#### Is this search any good?\n"
        "Trying a few searches by eye can mislead: we remember the ones that worked. So we "
        "keep a fixed list of searches where **we already know the right film**, run them "
        "all, and count how often the search finds it.")
    st.markdown(
        "1. **Write down** a description and the film you mean.\n"
        "2. **Run** every description through the search.\n"
        "3. **Check** where the right film came. The search shows 5 films, so anything "
        "lower is a miss.\n"
        "4. **Change one thing** in the search, run the same list again, and see if the "
        "score moves.")
    st.markdown(COMPARING[key])
    with st.expander("How to read the score, and how far to trust it"):
        st.markdown(
            "- **MRR (mean reciprocal rank):** the one number to compare by. Each search scores "
            "1 ÷ the right film's position (1st = 1, 2nd = 0.5, 5th = 0.2), and the scores are "
            "averaged. 0 to 1, higher is better.\n"
            "- **Right film first:** it was the top result. Higher is better.\n"
            "- **In the top 5:** a person would have seen it. The easiest score to explain.\n"
            "- **Median rank:** line up the positions of the right films and take the middle "
            "one. Lower is better. A median of 20 means half the films came 20th or better.\n"
            "- **The list is small.** A gap of one or two searches could be luck.\n"
            "- **One right answer.** Another film may also fit, and still counts as a miss.\n"
            "- **Who writes matters.** Searches written in your own words are a fairer test "
            "than tidy ones.")
    titles = described_titles()
    if LIGHT:
        methods = {name: shown for name, shown in methods.items()
                   if name not in ("minilm", "chunk100", "chunk300")}
        with st.expander("Scores for every method, as measured on 24 searches"):
            st.markdown(RECORDED)
    else:
        add_form(key, titles)

    cases = search_eval.read_queries()
    unknown = [title for _, title in cases if title not in titles]
    if unknown:
        st.warning(f"Skipped, no described film by that name: {', '.join(unknown)}")
    cases = [(query, title) for query, title in cases if title in titles]
    if not cases:
        st.info("No searches yet.")
        return
    with st.spinner("Scoring the searches..."):
        ranks = {name: [rank_for(name, query, titles[title]) for query, title in cases]
                 for name in methods}

    st.markdown("**Score**")
    rows = ["| Method | MRR | Right film first | In the top 5 | Median rank |", "|---|---|---|---|---|"]
    for name, shown in methods.items():
        first, top5, middle = search_eval.summary(ranks[name])
        rows.append(f"| {shown} | **{search_eval.mrr(ranks[name]):.2f}** | {first} of {len(cases)} "
                    f"| {top5} of {len(cases)} | {middle:g} |")
    st.markdown("\n".join(rows))

    st.markdown("#### The test searches")
    st.markdown(
        f"This is the exam the search has to sit: {len(cases)} questions with known answers. "
        "**Search** is what someone typed, **Right film** is what they meant, and the number "
        "is where the search put that film: 1 means first, ✅ means in the top 5, and 360 "
        "means 359 other films came ahead of it. Newest searches are at the top.")
    rows = ["| Search | Right film | " + " | ".join(methods.values()) + " |",
            "|---|---|" + "---|" * len(methods)]
    for i, (query, title) in reversed(list(enumerate(cases))):
        cells = []
        for name in methods:
            rank = ranks[name][i]
            cells.append("not found" if rank is None else f"{rank} ✅" if rank <= 5 else f"{rank}")
        safe = query.replace("|", "/")
        rows.append(f"| {safe} | {label(titles[title])} | " + " | ".join(cells) + " |")
    st.markdown("\n".join(rows))


def keyword_search() -> None:
    st.markdown("Describe a film. You get the films whose text contains your words.")
    query = ask()
    if query:
        try:
            stories, index, _ = load_texts()
        except sqlite3.Error:
            st.error("Descriptions not found. Run scripts/add_descriptions.py.")
            return
        found = keywords.search(query, index, counts)
        if not found:
            st.info("No film contains any of those words.")
        for place, (film, matched) in enumerate(found, 1):
            result(place, film, stories, f"Matched: **{', '.join(sorted(matched))}**")
    explain(
        "It looks for your words in each film's title, genres and description.",
        "A film gets one point for each different word found. Ties go to the more liked film.",
        "Very common words such as *the* and *about* are ignored.",
        "**Strength:** simple, fast, and you can see why a film came up.",
        "**Weakness:** it does not know that *alive* and *comes to life* mean the same.")


def keyword_tab() -> None:
    st.subheader("Keyword matching")
    search_part, eval_part = st.tabs(["Search", "Evaluations"])
    with search_part:
        keyword_search()
    with eval_part:
        try:
            evaluations("keyword", {"keyword": "Keyword"})
        except (ImportError, OSError, sqlite3.Error):
            st.error("Evaluations need the descriptions and the search models.")


EXAMPLE = "a toy comes alive"
COMPARED = ["playthings that move on their own", "a toy shop goes bankrupt",
            "soldiers fight in a war"]


def embedding_primer() -> None:
    st.divider()
    st.subheader("What is an embedding?")
    st.markdown(
        "A computer cannot compare meanings directly, but it can compare numbers. An "
        "**embedding** turns a piece of text into a list of numbers that stands for its "
        "meaning. Texts that mean similar things get similar lists, even when they share "
        "no words.")
    try:
        _, model, _, _, _ = load_model()
        vectors = model.encode([EXAMPLE, *COMPARED], normalize_embeddings=True)
    except (ImportError, OSError):
        st.info("The example needs the search model.")
    else:
        first = ", ".join(f"{value:.2f}" for value in vectors[0][:6])
        st.markdown(f"**Try it:** *{EXAMPLE}* becomes `[{first}, ... ]`, "
                    f"{len(vectors[0])} numbers in all.")
        rows = [f"| Compared with *{EXAMPLE}* | Similarity |", "|---|---|"]
        rows += [f"| {text} | {float(vectors[0] @ other):.2f} |"
                 for text, other in zip(COMPARED, vectors[1:])]
        st.markdown("\n".join(rows))
        st.caption("Higher means closer. These are computed by the model as you watch. "
                   "Compare the rows with each other; a single score means little alone.")
    st.subheader("The model used here")
    st.markdown(
        "| | |\n|---|---|\n"
        "| **Name** | bge-small-en-v1.5, from the Beijing Academy of Artificial Intelligence |\n"
        "| **Kind** | A small transformer (BERT design), trained to place similar texts close |\n"
        "| **Output** | 384 numbers for any text |\n"
        "| **Reads** | Up to 512 tokens (pieces of words); the rest is cut off |\n"
        "| **Closeness** | Cosine similarity: how nearly two lists point the same way |\n"
        "| **Runs** | On this computer; your search is not sent anywhere |")
    st.subheader("How this search works")
    st.markdown(
        "1. **In advance:** each film's title, genres and description became one embedding.\n"
        "2. **When you search:** your words become an embedding too.\n"
        "3. **Then:** the films with the closest embeddings are shown.\n\n"
        "**Weakness:** it cannot say why a film matched, words in titles can pull results, "
        "and the end of a long description is never read. The Evaluations tab also scores "
        "a second model, all-MiniLM-L6-v2.")


def semantic_search() -> None:
    st.markdown("Describe a film. You get the films whose meaning is closest.")
    query = ask()
    if query:
        try:
            stories, _, _ = load_texts()
            nearest, model, prefix, vectors, ids = load_model()
        except (ImportError, OSError, sqlite3.Error):
            st.error("Search is not set up. Install the requirements and run scripts.embed.")
            return
        wanted = model.encode(prefix + query, normalize_embeddings=True)
        for place, (film, _) in enumerate(nearest(wanted, vectors, ids), 1):
            result(place, film, stories)
    embedding_primer()


def semantic_tab() -> None:
    st.subheader("Semantic search: one embedding per film")
    search_part, eval_part = st.tabs(["Search", "Evaluations"])
    with search_part:
        semantic_search()
    with eval_part:
        try:
            evaluations("semantic", {"bge": "bge (used here)", "minilm": "MiniLM", "keyword": "Keyword"})
        except (ImportError, OSError, sqlite3.Error):
            st.error("Evaluations need the descriptions and the search models.")


@st.cache_resource(show_spinner="Loading the chunks...")
def load_chunks(size: int):
    import numpy as np
    from recommender import chunks

    stored = np.load(chunks.chunks_file(DATA, size))
    return stored["ids"], stored["parts"], stored["vectors"]


def chunk_search() -> None:
    from recommender import chunks

    st.markdown("Describe a film. Each description is cut into passages, and you get the "
                "films with the **closest passage**.")
    size = 200 if LIGHT else st.select_slider("Words in a chunk", list(chunks.SIZES), key="size")
    query = ask()
    if query:
        stories, _, _ = load_texts()
        _, model, prefix, _, _ = load_model(chunks.MODEL)
        ids, parts, vectors = load_chunks(size)
        wanted = model.encode(prefix + query, normalize_embeddings=True)
        for place, (film, row) in enumerate(
                chunks.best_per_film(wanted, vectors, ids, top=5), 1):
            title, year, genres = films[film]
            pieces = chunks.split(load_texts()[0][film][0], size, chunks.SIZES[size])
            with st.container(border=True):
                st.markdown(f"**{place}. {title}** ({year})")
                st.caption(" · ".join(genres[:3]))
                st.markdown(f"**Passage that matched** ({int(parts[row]) + 1} of {len(pieces)}):")
                st.text(pieces[int(parts[row])])
                st.caption(f"[Source]({stories[film][1]})")
    st.divider()
    st.subheader("What is chunking?")
    st.markdown(
        "A model can only read so much at once. Our model stops at 512 tokens, so with one embedding per film "
        "the end of a long description is never read. **Chunking** cuts the text into "
        "smaller pieces first, and each piece gets its own embedding.")
    st.code("long description -> chunks -> one embedding each -> find the closest chunk",
            language=None)
    st.markdown(
        "- **Chunk size:** too small loses context; too big blurs the details.\n"
        "- **Overlap:** neighbouring chunks share some words, so an idea cut at the edge "
        "is not lost.\n"
        "- **Title on every chunk:** each piece still says which film it is about.\n"
        "- **Film score:** its single best chunk.\n"
        "- **The catch:** long descriptions have more chunks, so more chances to match by "
        "accident. There is also more to store and search.")


def see_chunks() -> None:
    from recommender import chunks

    st.markdown("Pick a film to see how its description is cut.")
    titles = described_titles()
    title = st.selectbox("Film", list(titles), index=None, placeholder="Type a title",
                         key="chunk-film")
    size = 200 if LIGHT else st.select_slider("Words in a chunk", list(chunks.SIZES), key="see-size")
    if title is None:
        return
    text = load_texts()[0][titles[title]][0]
    pieces = chunks.split(text, size, chunks.SIZES[size])
    st.markdown(f"**{len(text.split()):,} words** become **{len(pieces)} chunks**, "
                f"each sharing {chunks.SIZES[size]} words with the next.")
    _, model, _, _, _ = load_model(chunks.MODEL)
    whole = f"{title}. {text}"
    read = model.count_tokens(whole)
    if read > model.max_seq_length:
        st.warning(f"Without chunking this is about {read:,} tokens. The model reads "
                   f"{model.max_seq_length}, so about {1 - model.max_seq_length / read:.0%} "
                   "of it is never seen.")
    else:
        st.info("This description is short enough to be read whole.")
    for number, piece in enumerate(pieces, 1):
        with st.expander(f"Chunk {number} ({len(piece.split())} words)", expanded=number <= 2):
            st.text(piece)


def chunking_tab() -> None:
    st.subheader("Semantic search: chunk embeddings")
    search_part, see_part, eval_part = st.tabs(["Search", "See the chunks", "Evaluations"])
    try:
        with search_part:
            chunk_search()
        with see_part:
            see_chunks()
        with eval_part:
            evaluations("chunking", {
                "bge": "No chunking", "chunk100": "100 words", "chunk200": "200 words",
                "chunk300": "300 words", "keyword": "Keyword"})
    except (ImportError, OSError, sqlite3.Error):
        st.error("Chunking is not set up. Run scripts.embed_chunks.")


def hybrid_search() -> None:
    st.markdown("Describe a film. Keyword matching and chunk embeddings each rank the films, "
                "and the two lists are combined.")
    query = ask()
    if query:
        stories, _, _ = load_texts()
        by_words = ranking("keyword", query)
        by_meaning = ranking(f"chunk{HYBRID_CHUNK}", query)
        calculation = ["| Film | By words | By meaning | Sum | Score |", "|---|---|---|---|---|"]
        for place, (film, score) in enumerate(hybrid.fuse(by_words, by_meaning)[:5], 1):
            word_rank = search_eval.rank_of(film, by_words)
            meaning_rank = search_eval.rank_of(film, by_meaning)
            result(place, film, stories,
                   f"By words: **{word_rank or 'no match'}** · "
                   f"By meaning: **{meaning_rank or 'no match'}**")
            parts = " + ".join(f"1/{hybrid.K + rank}" for rank in (word_rank, meaning_rank) if rank)
            calculation.append(f"| {label(film).replace('|', '/')} | {word_rank or '-'} | "
                               f"{meaning_rank or '-'} | {parts} | {score:.4f} |")
        st.subheader("The calculation for your search")
        st.markdown("\n".join(calculation))
    st.divider()
    st.subheader("What is hybrid search?")
    st.markdown(
        "Words and meaning fail in different ways. Keyword matching is exact but does not "
        "know that two phrases mean the same. Embeddings know that, but can miss a name or a "
        "specific detail. **Hybrid search** uses both.")
    st.subheader("How it was built")
    st.markdown(
        "Your sentence goes through two searches from the earlier tabs, and their lists are "
        "merged. No new model or embeddings were needed.\n\n"
        "1. **Rank by words.** Count how many of your words appear in each film's title, "
        "genres and description. Films with none are left out.\n"
        "2. **Rank by meaning.** Your sentence becomes an embedding (bge-small) and is "
        f"compared with every {HYBRID_CHUNK}-word chunk. Each film is ranked by its closest "
        "chunk.\n"
        "3. **Merge** the two lists with **reciprocal rank fusion**, and show the top five.")
    st.code(f"score = 1 / ({hybrid.K} + position by words)  +  "
            f"1 / ({hybrid.K} + position by meaning)", language=None)
    st.markdown(
        "- **Why positions, not raw scores?** A word count of 4 and a similarity of 0.71 are "
        "on different scales, so adding them would mean nothing.\n"
        f"- **Why {hybrid.K}?** It is the customary value and was not tuned. It stops one "
        "1st place from outweighing everything else.\n"
        "- **Does it help?** See the Evaluations tab, which scores it beside its two "
        "ingredients.\n"
        "- **Weakness:** a film ranked well by one list can be pulled down by the other.")
    st.markdown("**A worked example**")
    rows = ["| Film | By words | By meaning | Score |", "|---|---|---|---|"]
    for name, first, second in (("A", 1, 100), ("B", 10, 10), ("C", 300, 1)):
        rows.append(f"| {name} | {first} | {second} | "
                    f"{1 / (hybrid.K + first) + 1 / (hybrid.K + second):.4f} |")
    st.markdown("\n".join(rows))
    st.markdown("Film **B** wins: fairly good in both beats excellent in only one.")


def hybrid_tab() -> None:
    st.subheader("Hybrid search")
    search_part, eval_part = st.tabs(["Search", "Evaluations"])
    try:
        with search_part:
            hybrid_search()
        with eval_part:
            evaluations("hybrid", {"hybrid": "Hybrid", "keyword": "Keyword",
                                   f"chunk{HYBRID_CHUNK}": "Chunks (200 words)"})
    except (ImportError, OSError, sqlite3.Error):
        st.error("Hybrid search is not set up. Run scripts.embed_chunks.")


st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")
st.markdown(STYLE, unsafe_allow_html=True)
st.title("🎬 Movie Recommender")
if not DATABASE.exists():
    st.error("Sample database not found. Build it with the scripts in the README.")
    st.stop()
liked, films, counts, popular = load()
# Re-assigning keeps values when their widgets are not on screen.
st.session_state.picks = st.session_state.get("picks", [])
st.session_state.query = st.session_state.get("query", "")
st.session_state.k = st.session_state.get("k", NEIGHBOURS)
st.session_state.size = st.session_state.get("size", 200)

tab = st.session_state.setdefault("tab", TABS[0])
for group, names in GROUPS.items():
    if group:
        st.sidebar.markdown(f"**{group.upper()}**")
    for name in names:
        st.sidebar.button(name, key=f"tab-{name}",
                          type="primary" if name == tab else "tertiary",
                          on_click=st.session_state.update, kwargs={"tab": name},
                          width="stretch")
dict(zip(TABS, (context_tab, keyword_tab, semantic_tab, chunking_tab, hybrid_tab,
               collaborative_tab, factor_tab)))[tab]()
