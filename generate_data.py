"""
generate_data.py
Run this FIRST to create movies.csv
"""

import pandas as pd
import numpy as np

np.random.seed(42)

genres = ['Action', 'Comedy', 'Drama', 'Romance', 'Sci-Fi',
          'Horror', 'Animation', 'Thriller', 'Fantasy', 'Adventure']

titles = [
    # Action
    'The Dark Knight', 'John Wick', 'Mad Max Fury Road', 'Die Hard', 'Top Gun Maverick',
    'Mission Impossible Fallout', 'The Bourne Identity', 'Casino Royale', 'Skyfall', 'Heat',
    # Comedy
    'The Hangover', 'Superbad', 'Step Brothers', 'Knives Out', 'Game Night',
    '21 Jump Street', 'Horrible Bosses', 'Bad Boys', 'Bridesmaids', 'The Grand Budapest Hotel',
    # Drama
    'The Shawshank Redemption', 'Forrest Gump', 'The Godfather', 'Cast Away', 'Good Will Hunting',
    'A Beautiful Mind', 'The Pursuit of Happyness', 'Spotlight', 'Marriage Story', 'Schindler List',
    # Romance
    'Titanic', 'The Notebook', 'La La Land', 'Pride and Prejudice', 'About Time',
    'Crazy Rich Asians', '500 Days of Summer', 'Eternal Sunshine', 'Before Sunrise', 'Her',
    # Sci-Fi
    'Star Wars A New Hope', 'Dune', 'The Martian', 'Arrival', 'Blade Runner 2049',
    'Ex Machina', 'Gravity', 'Contact', '2001 A Space Odyssey', 'Inception',
    # Horror
    'Get Out', 'A Quiet Place', 'Hereditary', 'The Conjuring', 'It',
    'Midsommar', 'Us', 'Sinister', 'The Babadook', 'Annihilation',
    # Animation
    'Toy Story', 'The Lion King', 'Up', 'WALL-E', 'Finding Nemo',
    'Coco', 'Inside Out', 'Zootopia', 'Moana', 'Encanto',
    # Thriller
    'Se7en', 'Gone Girl', 'Parasite', 'No Country for Old Men', 'Prisoners',
    'Zodiac', 'Memento', 'The Prestige', 'Fight Club', 'Interstellar',
    # Fantasy
    'The Lord of the Rings', 'Harry Potter Sorcerers Stone', 'The Hobbit',
    'Chronicles of Narnia', 'Doctor Strange', 'Thor Ragnarok', 'Avengers Endgame',
    'Black Panther', 'Joker', 'The Matrix',
    # Adventure
    'Jurassic Park', 'Jurassic World', 'Indiana Jones', 'Pirates of the Caribbean',
    'The Mummy', 'Jumanji', 'National Treasure', 'Guardians of the Galaxy',
    'Spider-Man No Way Home', 'Avatar',
]

rows = []
for i, title in enumerate(titles):
    genre = genres[i // 10]
    rows.append({
        'movie_id': i + 1,
        'title': title,
        'genre': genre,
        'runtime': int(np.random.randint(85, 175)),
        'rating': round(float(np.random.uniform(5.8, 9.5)), 1),
        'year': int(np.random.randint(1994, 2024)),
        'popularity': int(np.random.randint(200, 9999)),
        'family_friendly': int(genre in ['Animation', 'Adventure'] or
                               (genre == 'Comedy' and np.random.random() > 0.5))
    })

df = pd.DataFrame(rows)
df.to_csv('movies.csv', index=False)
print(f"✅ Created movies.csv with {len(df)} movies across {df['genre'].nunique()} genres.")
print(df.groupby('genre').size().to_string())
