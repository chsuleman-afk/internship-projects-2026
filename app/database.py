import mysql.connector
from dotenv import load_dotenv
import os

load_dotenv()

def get_connection():
    return mysql.connector.connect(
        host=os.getenv("DB_HOST"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database=os.getenv("DB_NAME"),
        port=int(os.getenv("DB_PORT", 3306))
    )

def save_results(clip_name, segments):
    conn = get_connection()
    cursor = conn.cursor()

    for seg in segments:
        cursor.execute("""
            INSERT INTO segments 
            (clip_name, segment_start, segment_end, segment_avg_logprob, urdu_sentence, roman_sentence)
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (
            clip_name,
            seg['segment_start'],
            seg['segment_end'],
            seg['segment_avg_logprob'],
            seg['urdu_sentence'],
            seg['roman_sentence']
        ))

        segment_id = cursor.lastrowid

        for word in seg['words']:
            cursor.execute("""
                INSERT INTO words
                (segment_id, clip_name, timestamp, word, word_confidence, status)
                VALUES (%s, %s, %s, %s, %s, %s)
            """, (
                segment_id,
                clip_name,
                word['timestamp'],
                word['word'],
                word['word_confidence'],
                word['status']
            ))

    conn.commit()
    cursor.close()
    conn.close()