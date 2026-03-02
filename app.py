import streamlit as st
import pandas as pd
import altair as alt

st.set_page_config(page_title="Premier League Story", layout="wide")


@st.cache_data
def load_matches():
    df23 = pd.read_csv("data/PL-season-2324.csv")
    df24 = pd.read_csv("data/PL-season-2425.csv")
    df23["Season"] = "2023-24"
    df24["Season"] = "2024-25"
    df = pd.concat([df23, df24], ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    return df


@st.cache_data
def build_league_table(df: pd.DataFrame) -> pd.DataFrame:
    # points
    df = df.copy()
    df["HomePoints"] = df["FTR"].map({"H": 3, "D": 1, "A": 0})
    df["AwayPoints"] = df["FTR"].map({"H": 0, "D": 1, "A": 3})

    # build team-level long table for season totals
    home_df = df[["Season", "HomeTeam", "FTHG", "FTAG", "HomePoints"]].copy()
    home_df = home_df.rename(
        columns={"HomeTeam": "Team", "FTHG": "GF", "FTAG": "GA", "HomePoints": "Points"}
    )

    away_df = df[["Season", "AwayTeam", "FTAG", "FTHG", "AwayPoints"]].copy()
    away_df = away_df.rename(
        columns={"AwayTeam": "Team", "FTAG": "GF", "FTHG": "GA", "AwayPoints": "Points"}
    )

    team_df = pd.concat([home_df, away_df], ignore_index=True)
    team_df["GD"] = team_df["GF"] - team_df["GA"]

    league_df = (
        team_df.groupby(["Season", "Team"], as_index=False)
        .agg(Points=("Points", "sum"), GF=("GF", "sum"), GA=("GA", "sum"), GD=("GD", "sum"))
    )

    league_df = league_df.sort_values(
        ["Season", "Points", "GD", "GF"], ascending=[True, False, False, False]
    )
    league_df["Position"] = league_df.groupby("Season").cumcount() + 1
    return league_df


def chart_q1_team_performance(league_df: pd.DataFrame) -> alt.Chart:
    season_sel = alt.selection_point(
        fields=["Season"],
        bind=alt.binding_radio(options=["2023-24", "2024-25"], name="Season: "),
        value="2023-24",
    )

    team_select = alt.selection_point(fields=["Team"], toggle=False)

    return (
        alt.Chart(league_df)
        .transform_filter(season_sel)
        .mark_circle(size=80)
        .encode(
            y=alt.Y("Team:N", sort=alt.SortField(field="Points", order="descending"), title=None),
            x=alt.X("Points:Q", title="Points"),
            color=alt.condition(team_select, alt.value("black"), alt.value("lightgray")),
            tooltip=[
                alt.Tooltip("Team:N"),
                alt.Tooltip("Position:Q"),
                alt.Tooltip("Points:Q"),
                alt.Tooltip("GD:Q"),
                alt.Tooltip("GF:Q"),
                alt.Tooltip("GA:Q"),
            ],
        )
        .add_params(season_sel, team_select)
        .properties(height=520, title="Q1: Team performance")
    )

def chart_q2_rolling_goals(df: pd.DataFrame, roll_w: int = 5) -> alt.Chart:
    home = df[["Season", "Date", "HomeTeam", "FTHG"]].rename(
        columns={"HomeTeam": "Team", "FTHG": "GoalsFor"}
    )
    away = df[["Season", "Date", "AwayTeam", "FTAG"]].rename(
        columns={"AwayTeam": "Team", "FTAG": "GoalsFor"}
    )
    team_goals = pd.concat([home, away], ignore_index=True)

    team_goals = team_goals.sort_values(["Season", "Team", "Date"]).copy()
    team_goals["Matchweek"] = team_goals.groupby(["Season", "Team"]).cumcount() + 1
    team_goals["RollingGoalsFor"] = (
        team_goals.groupby(["Season", "Team"])["GoalsFor"]
        .transform(lambda s: s.rolling(roll_w, min_periods=1).mean())
    )

    season_sel = alt.selection_point(
        fields=["Season"],
        bind=alt.binding_select(options=["2023-24", "2024-25"], name="Season: "),
        value="2023-24",
    )

    teams = sorted(team_goals["Team"].unique().tolist())
    team_sel = alt.selection_point(
        fields=["Team"],
        bind=alt.binding_select(options=teams, name="Team: "),
        value=teams[0],
    )

    return (
        alt.Chart(team_goals)
        .transform_filter(season_sel)
        .transform_filter(team_sel)
        .mark_line()
        .encode(
            x=alt.X("Matchweek:Q", title="Matchweek"),
            y=alt.Y("RollingGoalsFor:Q", title=f"{roll_w}-match rolling avg goals"),
            tooltip=[
                alt.Tooltip("Season:N"),
                alt.Tooltip("Team:N"),
                alt.Tooltip("Matchweek:Q"),
                alt.Tooltip("GoalsFor:Q", title="Goals (match)"),
                alt.Tooltip("RollingGoalsFor:Q", title="Rolling avg"),
            ],
        )
        .add_params(season_sel, team_sel)
        .properties(height=320, title="Q2: Attacking consistency (rolling goals)")
    )


def chart_q3_home_away_points(df: pd.DataFrame) -> alt.Chart:
    df = df.copy()
    df["HomePoints"] = df["FTR"].map({"H": 3, "D": 1, "A": 0})
    df["AwayPoints"] = df["FTR"].map({"H": 0, "D": 1, "A": 3})

    home_pts = df.groupby(["Season", "HomeTeam"], as_index=False)["HomePoints"].sum()
    home_pts = home_pts.rename(columns={"HomeTeam": "Team", "HomePoints": "HomePts"})

    away_pts = df.groupby(["Season", "AwayTeam"], as_index=False)["AwayPoints"].sum()
    away_pts = away_pts.rename(columns={"AwayTeam": "Team", "AwayPoints": "AwayPts"})

    ha = home_pts.merge(away_pts, on=["Season", "Team"], how="outer").fillna(0)
    ha["HomePts"] = ha["HomePts"].astype(int)
    ha["AwayPts"] = ha["AwayPts"].astype(int)

    season_sel = alt.selection_point(
        fields=["Season"],
        bind=alt.binding_select(options=["2023-24", "2024-25"], name="Season: "),
        value="2023-24",
    )
    brush = alt.selection_interval()

    max_pts = int(max(ha["HomePts"].max(), ha["AwayPts"].max()))
    diag = (
        alt.Chart(pd.DataFrame({"x": [0, max_pts], "y": [0, max_pts]}))
        .mark_line(strokeDash=[6, 6])
        .encode(x="x:Q", y="y:Q")
    )

    scatter = (
        alt.Chart(ha)
        .transform_filter(season_sel)
        .mark_circle(size=90)
        .encode(
            x=alt.X("HomePts:Q", title="Home points"),
            y=alt.Y("AwayPts:Q", title="Away points"),
            tooltip=[alt.Tooltip("Team:N"), alt.Tooltip("HomePts:Q"), alt.Tooltip("AwayPts:Q")],
            opacity=alt.condition(brush, alt.value(1), alt.value(0.25)),
        )
        .add_params(season_sel, brush)
        .properties(width=540, height=360, title="Q3: Home vs away points (brush teams)")
    )

    table = (
        alt.Chart(ha)
        .transform_filter(season_sel)
        .transform_filter(brush)
        .transform_calculate(HomeAdv="datum.HomePts - datum.AwayPts")
        .mark_bar()
        .encode(
            y=alt.Y("Team:N", sort=alt.SortField(field="HomeAdv", order="descending"), title=None),
            x=alt.X("HomeAdv:Q", title="Home advantage (HomePts − AwayPts)"),
            tooltip=[
                alt.Tooltip("Team:N"),
                alt.Tooltip("HomePts:Q"),
                alt.Tooltip("AwayPts:Q"),
                alt.Tooltip("HomeAdv:Q", title="Home advantage"),
            ],
        )
        .properties(width=320, height=360, title="Selected teams: home advantage")
    )

    return (diag + scatter) | table


# -------------------- APP --------------------
df = load_matches()
league_df = build_league_table(df)

st.title("Premier League, Two Seasons: Consistency, Peaks, and Home Advantage")
st.markdown(
    "This story uses match-level data from the 2023–24 and 2024–25 seasons to ask a single question: "
    "**what patterns separate strong teams from the rest, and where do those patterns come from?**"
)

st.header("1) Team Performance")
st.write("Points summarize outcomes. Click a team to focus attention and compare the spacing between contenders and the mid-table pack.")
st.altair_chart(chart_q1_team_performance(league_df), use_container_width=True)
st.caption("Interpretation: points and goal difference usually move together, but the gaps between teams can hide very different paths to performance.")

st.header("2) Attacking consistency: steady output versus spikes")
st.write("A rolling average smooths match-to-match noise and shows whether scoring output holds up over time.")
st.altair_chart(chart_q2_rolling_goals(df, roll_w=5), use_container_width=True)
st.caption("Interpretation: the most convincing attacks look repeatable across matchweeks rather than clustered into short hot streaks.")

st.header("3) Home advantage is not uniform")
st.write("Some clubs look balanced home and away. Others depend heavily on home points. Brush teams on the scatter to compare patterns.")
st.altair_chart(chart_q3_home_away_points(df), use_container_width=True)
st.caption("Interpretation: ‘home advantage’ shows up as a point gap, but the size of that gap differs substantially by club.")

st.caption("DATA 227 Homework 4. Built and deployed with Streamlit.")