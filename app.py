"""Local movie recommender in three screens: welcome, popular and for you.

    .venv/bin/streamlit run app.py
"""

from collections import Counter, defaultdict
from contextlib import closing
from html import escape
from itertools import islice
from pathlib import Path
import re
import sqlite3

import streamlit as st

from recommender.neighbours import TOP, closest, recommend
from recommender.popularity import LIKED

DATABASE = Path(__file__).resolve().parent / "data/local/movielens_sample_10k.sqlite"
PICKS = 5
YOU = "you"  # Cannot clash with the numeric user IDs.
PER_ROW = 5
STARTERS = 15
NEIGHBOURS = 50  # The best of the values tested: see docs/EVALUATION.md.
MIN_RATINGS = 100  # Stops one 5-star rating topping the highest rated list.
SCREENS = ["Welcome", "Popular", "For you"]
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
        rated = db.execute(
            "SELECT movie_id, avg(rating), count(*) FROM ratings GROUP BY movie_id "
            "HAVING count(*) >= ? ORDER BY avg(rating) DESC, count(*) DESC, movie_id LIMIT ?",
            (MIN_RATINGS, TOP)).fetchall()
    counts = Counter(film for chosen in liked.values() for film in chosen)
    popular = sorted(counts, key=lambda film: (-counts[film], film))
    return dict(liked), films, counts, popular, rated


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


def context(title: str, seeing: str, how: str, next_step: str) -> None:
    """The same short explanation at the top of every screen."""
    st.subheader(title)
    with st.container(border=True):
        st.markdown(f"**What you're seeing:** {seeing}\n\n"
                    f"**How it's chosen:** {how}\n\n"
                    f"**Next:** {next_step}")


def welcome() -> None:
    context("Welcome: the highest rated films",
            "Films that viewers scored best. This app helps you find your next film, "
            "going from general suggestions to personal ones.",
            f"Average star rating, counting only films with at least {MIN_RATINGS} ratings, "
            "so one enthusiastic fan cannot put a film on top.",
            "See what the most people enjoy, then pick your own favourites.")
    grid(rated, lambda place, item: card(
        place, item[0], f"★ {item[1]:.1f} from {item[2]:,} ratings", item[1] / 5))


def popular_screen() -> None:
    context("Popular: films people like",
            "Recommendations anyone would get. They do not depend on your taste yet.",
            "The number of people who gave the film 4 stars or more. A film can be here "
            "without the highest average, because far more people have watched it.",
            "Tell us a few films you like, to get your own list.")
    grid(popular[:TOP], lambda place, film: card(
        place, film, f"Liked by {counts[film]:,} people", None))


def for_you() -> None:
    context("For you: your own recommendations",
            "A list built from the films you pick.",
            f"We find the {NEIGHBOURS} people whose likes overlap yours the most, and suggest "
            "what they enjoyed that you have not picked.",
            f"Pick at least {PICKS} films below. Your list appears as soon as you do.")
    st.multiselect("Search", [f for f in popular if counts[f] >= 20], key="picks",
                   format_func=label, label_visibility="collapsed",
                   placeholder="Type a title, or click films below")
    picks = set(st.session_state.picks)
    if len(picks) < PICKS:
        st.progress(len(picks) / PICKS, text=f"{len(picks)} of {PICKS} picked")
        grid(popular[:STARTERS], starter)
        return

    st.button("Choose again", on_click=lambda: st.session_state.update(picks=[]))
    everyone = {**liked, YOU: picks}
    neighbours = [user for _, user in closest(YOU, everyone, NEIGHBOURS)]
    st.subheader("Your recommendations")
    st.caption("Each card shows how many of those similar people liked the film. "
               "Choose again to see how different picks change the list.")

    def mine(place, film):
        found = sum(film in liked[user] for user in neighbours)
        reason = (f"Liked by {found} of {len(neighbours)} similar people" if found
                  else "Popular pick")
        card(place, film, reason, found / len(neighbours) if found else None)

    grid(recommend(YOU, everyone, picks, popular, NEIGHBOURS), mine)


def move(by: int) -> None:
    st.session_state.screen += by


st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")
st.markdown(STYLE, unsafe_allow_html=True)
st.title("🎬 Movie Recommender")
if not DATABASE.exists():
    st.error("Sample database not found. Build it with the scripts in the README.")
    st.stop()
liked, films, counts, popular, rated = load()
# Re-assigning keeps the picks when their widgets are not on screen.
st.session_state.picks = st.session_state.get("picks", [])
screen = st.session_state.setdefault("screen", 0)

back, middle, forward = st.columns([1, 4, 1], vertical_alignment="center")
if screen > 0:
    back.button("← Back", on_click=move, args=(-1,), width="stretch")
middle.progress((screen + 1) / len(SCREENS),
                text=f"Step {screen + 1} of {len(SCREENS)}: {SCREENS[screen]}")
if screen < len(SCREENS) - 1:
    forward.button("Next →", on_click=move, args=(1,), type="primary", width="stretch")

(welcome, popular_screen, for_you)[screen]()
