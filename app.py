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

from recommender import keywords, search_eval
from recommender.neighbours import closest, recommend
from recommender.popularity import LIKED

DATA = Path(__file__).resolve().parent / "data/local"
DATABASE = DATA / "movielens_sample_10k.sqlite"
PICKS = 5
YOU = "you"  # Cannot clash with the numeric user IDs.
PER_ROW = 5
STARTERS = 15
NEIGHBOURS = 50  # Default k, the best of the values tested: see docs/EVALUATION.md.
K_CHOICES = [1, 5, 10, 50, 100, 500]
TABS = ["1. Context", "2. Collaborative filtering", "3. Keyword matching",
        "4. Semantic search"]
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
        "| 2. Collaborative filtering | 5 films you like | Films that similar people liked |\n"
        "| 3. Keyword matching | A description | Films whose text has your words |\n"
        "| 4. Semantic search | A description | Films whose meaning is closest |")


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


def collaborative_tab() -> None:
    st.subheader("Collaborative filtering")
    st.markdown(f"Pick at least {PICKS} films you like to get recommendations.")
    st.multiselect("Search", [f for f in popular if counts[f] >= 20], key="picks",
                   format_func=label, label_visibility="collapsed",
                   placeholder="Type a title, or click films below")
    k = st.select_slider("K: how many similar people to ask", K_CHOICES, key="k")
    picks = set(st.session_state.picks)
    if len(picks) < PICKS:
        st.progress(len(picks) / PICKS, text=f"{len(picks)} of {PICKS} picked")
        grid(popular[:STARTERS], starter)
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
    bags = keywords.film_texts(DATA)
    return stories, bags


@st.cache_resource(show_spinner="Loading the search model...")
def load_model(name: str = MODEL):
    """Imported here so the other tabs work without the search library."""
    import numpy as np
    from sentence_transformers import SentenceTransformer
    from recommender import search

    model_name, prefix = search.MODELS[name]
    stored = np.load(search.vectors_file(name))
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


@st.cache_data(show_spinner=False)
def rank_for(method: str, query: str, film: int) -> int | None:
    """Where the right film lands among all described films."""
    _, bags = load_texts()
    if method == "keyword":
        results = keywords.search(query, bags, counts, len(bags))
    else:
        nearest, model, prefix, vectors, ids = load_model(method)
        wanted = model.encode(prefix + query, normalize_embeddings=True)
        results = nearest(wanted, vectors, ids, len(ids))
    return search_eval.rank_of(film, results)


@st.cache_data(show_spinner=False)
def described_titles() -> dict:
    """Database title to film ID, for films that can be searched."""
    _, bags = load_texts()
    with closing(sqlite3.connect(DATABASE.as_uri() + "?mode=ro", uri=True)) as db:
        return {title: film for film, title in db.execute(
            "SELECT movie_id, title FROM movies ORDER BY title") if film in bags}


COMPARING = {
    "keyword": "**Here:** this is the simple method, and the score to beat. Anything more "
               "clever has to do better than this to be worth its cost.",
    "semantic": "**Here:** two embedding models sit beside keyword matching. The question "
                "is whether searching by meaning beats searching for words.",
}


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
            stories, bags = load_texts()
        except sqlite3.Error:
            st.error("Descriptions not found. Run scripts/add_descriptions.py.")
            return
        found = keywords.search(query, bags, counts)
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


def semantic_search() -> None:
    st.markdown("Describe a film. You get the films whose meaning is closest.")
    query = ask()
    if query:
        try:
            stories, _ = load_texts()
            nearest, model, prefix, vectors, ids = load_model()
        except (ImportError, OSError, sqlite3.Error):
            st.error("Search is not set up. Install the requirements and run scripts.embed.")
            return
        wanted = model.encode(prefix + query, normalize_embeddings=True)
        for place, (film, _) in enumerate(nearest(wanted, vectors, ids), 1):
            result(place, film, stories)
    explain(
        "An **embedding** is a list of numbers standing for the meaning of a piece of text. "
        "Here it has 384 numbers.",
        "Each film's title, genres and description were turned into an embedding in advance.",
        "**Semantic search** turns your words into an embedding too, and shows the closest films.",
        "The model is bge-small, running on this computer.",
        "**Weakness:** it cannot say why a film matched, words in titles can pull results, "
        "and it reads only the start of a long description.")


def semantic_tab() -> None:
    st.subheader("Semantic search and embeddings")
    search_part, eval_part = st.tabs(["Search", "Evaluations"])
    with search_part:
        semantic_search()
    with eval_part:
        try:
            evaluations("semantic", {"bge": "bge (used here)", "minilm": "MiniLM", "keyword": "Keyword"})
        except (ImportError, OSError, sqlite3.Error):
            st.error("Evaluations need the descriptions and the search models.")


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

tab = st.session_state.setdefault("tab", TABS[0])
for name in TABS:
    st.sidebar.button(name, key=f"tab-{name}", type="primary" if name == tab else "tertiary",
                      on_click=st.session_state.update, kwargs={"tab": name}, width="stretch")
dict(zip(TABS, (context_tab, collaborative_tab, keyword_tab, semantic_tab)))[tab]()
