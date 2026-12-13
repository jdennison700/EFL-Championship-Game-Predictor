# EFL Championship Game Predictor

A machine learning project that estimates the probability of a home win in English Football League (EFL) Championship matches, using historical results, custom Elo ratings and rolling form statistics.

## Overview

A **Logistic Regression** model is trained on the 2019/20 to 2024/25 seasons and predicts matches from the 2025/26 season onwards. It predicts whether the home team will win, so draws and away wins count as the same outcome.

The model compares the home and away teams on:

*   **Elo Ratings**: Strength ratings updated after every match, with a home advantage adjustment and regression towards the mean between seasons.
*   **Team Form**: Win rate, goals scored, goals conceded and goal difference, both season-to-date and over the last 5 games.
*   **Rest Days**: Days since each team's previous match, capped at 21.

## Files

*   `game_predictor.py`: The main application. It handles data loading, feature engineering, model training, evaluation and interactive mode.
*   `season_combiner.py`: Downloads the latest 2026/27 fixtures and results from [fixturedownload.com](https://fixturedownload.com) and merges all the season CSV files into one.
*   `Datasets/`: The season CSV files and the combined dataset. File names and the `Season` column use the year a season starts, so `2026` means 2026/27.
*   `requirements.txt`: Python dependencies.

## Prerequisites

*   Python 3.14 or later
*   Google Chrome (used by Selenium to download the latest data)
*   An internet connection

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run the script from the repository root:

```bash
python game_predictor.py
```

Each run:

1.  Deletes `Datasets/championship-2026-UTC.csv` and downloads a fresh copy.
2.  Rebuilds the combined dataset.
3.  Trains the model and prints the log loss on completed games from 2025/26 onwards (lower is better).
4.  Starts interactive mode.

### Interactive Mode

*   **Pick a date**: Enter a date as `YYYY-MM-DD` to list every game that day with its home win probability. Played games also show the result.
*   **Next fixtures**: Press Enter without typing a date to see the next date with unplayed fixtures (including today).
*   **Exit**: Type `exit` to close the program.

Example:

```
Enter a date (YYYY-MM-DD) [Default: next fixtures]: 2026-12-12

--- Games for 2026-12-12 ---
Preston North End vs Middlesbrough: Home Win Prob 23.1% | Result 1 - 3
Queens Park Rangers vs Watford: Home Win Prob 56.8% | Result 3 - 2
```

Dates are available from the 2025/26 season onwards. A game shows "No prediction" when a team does not have enough history, such as its first match of a season.
