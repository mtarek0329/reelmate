# Movie Recommender

A command-line program that suggests movies and builds a weekly watch plan. University project for an AI course.

**Stack:** Python, pandas, scikit-learn

## How it works

- **Cosine similarity** finds movies close to the ones you like
- **Rule-based filtering** ranks movies by genre, runtime and rating
- **A small neural network (MLP)** scores how well a movie matches your preferences

## Run it

```bash
pip install -r requirements.txt
python recommender.py    # asks for your preferences
python evaluate.py       # compares the methods
```

`movies.csv` is the public TMDB 5000 Movies dataset. `generate_data.py` creates a small sample dataset instead and **overwrites `movies.csv`**.

## Known limitations

- The neural network learns from labels made by the program's own rules, so its near-perfect accuracy does not measure real user taste.
