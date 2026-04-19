import subprocess
import os
import re
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ── Audio extraction from Cell 6 ──────────────────────────────
def extract_audio(input_path, output_path):
    raw_audio = output_path.replace(".wav", "_raw.wav")

    subprocess.run([
        "ffmpeg", "-i", input_path,
        "-ac", "1", "-ar", "16000",
        "-sample_fmt", "s16", "-vn", "-y",
        raw_audio
    ], capture_output=True)

    subprocess.run([
        "ffmpeg", "-i", raw_audio,
        "-af", "highpass=f=80,loudnorm=I=-18:LRA=11:TP=-1.5",
        "-ar", "16000", "-ac", "1", "-sample_fmt", "s16", "-y",
        output_path
    ], capture_output=True)

    os.remove(raw_audio)
    return output_path

# ── Groq transcription replacing Cell 7 ──────────────────────
def transcribe(audio_path):
    with open(audio_path, "rb") as f:
        audio_data = f.read()

    result = client.audio.transcriptions.create(
        file=(os.path.basename(audio_path), audio_data),
        model="whisper-large-v3-turbo",
        language="ur",
        response_format="verbose_json",
        timestamp_granularities=["segment", "word"]
    )
    
    # Debug — print what Groq actually returns
    print("=== GROQ RESULT TYPE ===")
    print(type(result))
    print("=== HAS SEGMENTS ===")
    print(hasattr(result, 'segments'))
    print("=== HAS WORDS ===")
    print(hasattr(result, 'words'))
    print("=== WORDS VALUE ===")
    print(result.words if hasattr(result, 'words') else "NO WORDS ATTRIBUTE")
    print("=== FIRST SEGMENT ===")
    if hasattr(result, 'segments') and result.segments:
        print(result.segments[0])
    
    return result



def run_pipeline(audio_path, clip_name):
    print("=== NEW RUN_PIPELINE IS RUNNING ===")

def run_pipeline(audio_path, clip_name):
    result = transcribe(audio_path)

    segments = []
    if hasattr(result, 'segments') and result.segments:
        segments = result.segments

    all_words = []
    if hasattr(result, 'words') and result.words:
        all_words = result.words
    print(f"=== ALL WORDS COUNT: {len(all_words)} ===")
    print(f"=== FIRST WORD: {all_words[0] if all_words else 'EMPTY'} ===")

    output = []

    for seg in segments:
        if isinstance(seg, dict):
            urdu_text = fix_unicode(seg.get('text', '').strip())
            seg_start = float(seg.get('start', 0))
            seg_end = float(seg.get('end', 0))
            seg_logprob = seg.get('avg_logprob', 0.0)
        else:
            urdu_text = fix_unicode(seg.text.strip())
            seg_start = float(seg.start)
            seg_end = float(seg.end)
            seg_logprob = getattr(seg, 'avg_logprob', 0.0)

        if len(urdu_text) < 3:
            continue

        roman_text = transliterate(urdu_text)

        # Word matching using raw floats
        words_list = []
        for w in all_words:
            if isinstance(w, dict):
                w_start = float(w.get('start', 0))
                w_end = float(w.get('end', 0))
                word_text = fix_unicode(w.get('word', '').strip())
                prob = w.get('probability', 0.5)
            else:
                w_start = float(getattr(w, 'start', 0))
                w_end = float(getattr(w, 'end', 0))
                word_text = fix_unicode(getattr(w, 'word', '').strip())
                prob = getattr(w, 'probability', 0.5)

            # Compare floats with floats
            if w_start >= seg_start and w_start < seg_end:
                if not word_text:
                    continue
                words_list.append({
                    'timestamp': fmt_time(w_start),
                    'word': word_text,
                    'word_confidence': round(prob * 100),
                    'status': word_status(prob)
                })

        # fmt_time called here at the end only
        output.append({
            'segment_start': fmt_time(seg_start),
            'segment_end': fmt_time(seg_end),
            'segment_avg_logprob': round(seg_logprob, 3),
            'urdu_sentence': urdu_text,
            'roman_sentence': roman_text,
            'words': words_list
        })

    return output

# ── Filter and clean from Cell 8 ─────────────────────────────
UNICODE_FIX = {
    '\u0643': '\u06a9',
    '\u0649': '\u06cc',
    '\u0647': '\u06be',
    '\u06c1': '\u06be',
    '\u0629': '\u06c3',
    '\u064a': '\u06cc',
}

def fix_unicode(text):
    if not text:
        return text
    for arabic, urdu in UNICODE_FIX.items():
        text = text.replace(arabic, urdu)
    return ' '.join(text.split()).strip()

def filter_and_clean(segments):
    clean = []
    for seg in segments:
        if hasattr(seg, 'text'):
            text = seg.text.strip()
        elif isinstance(seg, dict):
            text = seg.get('text', '').strip()
        else:
            continue
        if len(text) < 3:
            continue
        clean.append(seg)
    return clean

# ── Transliteration from Cell 9 ───────────────────────────────
COMBINATIONS = [
    ('تھا','tha'),('تھی','thi'),('تھے','thay'),('تھیں','thain'),
    ('ھوا','hua'),('ھوئی','hui'),('ھوئے','huay'),
    ('کھ','kh'),('گھ','gh'),('چھ','chh'),('جھ','jh'),
    ('ڈھ','dh'),('ڑھ','rh'),('تھ','th'),('پھ','ph'),
    ('بھ','bh'),('آئی','aai'),('آئے','aay'),('آیا','aaya'),
    ('اور','aur'),('آپ','aap'),('آج','aaj'),
]

CHAR_MAP = {
    'ب':'b','پ':'p','ت':'t','ٹ':'t','ث':'s','ج':'j',
    'چ':'ch','ح':'h','خ':'kh','د':'d','ڈ':'d','ذ':'z',
    'ر':'r','ڑ':'r','ز':'z','س':'s','ش':'sh',
    'ص':'s','ض':'z','ط':'t','ظ':'z','ع':'','غ':'gh',
    'ف':'f','ق':'q','ک':'k','گ':'g','ل':'l','م':'m',
    'ن':'n','ں':'n','و':'o','ہ':'h','ھ':'h','ی':'i',
    'ے':'ay','ئ':'y','ء':'','ؤ':'w','آ':'aa','ا':'a',
    '۔':'.','،':',','؟':'?',
}

WORD_DICT = {
    'نے':'nay','کا':'ka','کی':'ki','کے':'kay','کو':'ko',
    'میں':'mein','ہے':'hai','ہیں':'hain','اور':'aur','کہ':'keh',
    'سے':'say','پر':'par','یہ':'yeh','وہ':'woh','جو':'jo',
    'بھی':'bhi','تھا':'tha','تھی':'thi','تھے':'thay',
    'نہیں':'nahin','ہاں':'haan','ابھی':'abhi','اب':'ab',
    'آج':'aaj','پھر':'phir','لیکن':'lekin','اگر':'agar',
    'پاکستان':'Pakistan','لاہور':'Lahore','کراچی':'Karachi',
    'اسلام آباد':'Islamabad','عمران':'Imran','خان':'Khan',
    'نواز':'Nawaz','شریف':'Sharif','حکومت':'hukumat',
    'ہے':'hai','ھے':'hai','نہیں':'nahin','بہت':'bohat',
}

def _transliterate_word(w):
    if re.match(r'^[A-Za-z0-9]', w):
        return w
    if w in WORD_DICT:
        return WORD_DICT[w]
    result = w
    for urdu, roman in COMBINATIONS:
        result = result.replace(urdu, roman)
    final = ''
    for ch in result:
        final += CHAR_MAP.get(ch, ch)
    return final if final.strip() else w

def transliterate(text):
    return ' '.join(_transliterate_word(w) for w in text.split())

# ── Word confidence status ────────────────────────────────────
def word_status(prob):
    p = prob * 100
    if p >= 90:   return 'HIGH'
    elif p >= 70: return 'MEDIUM'
    elif p >= 50: return 'LOW'
    else:         return 'VERY LOW'

def fmt_time(seconds):
    return f'{int(seconds//60)}:{int(seconds%60):02d}'


# ── Main pipeline function: match words to segments using global all_words ──
def run_pipeline(audio_path, clip_name):
    result = transcribe(audio_path)

    segments = []
    if hasattr(result, 'segments') and result.segments:
        segments = result.segments

    all_words = []
    if hasattr(result, 'words') and result.words:
        all_words = result.words

    output = []

    for seg in segments:
        if isinstance(seg, dict):
            urdu_text = fix_unicode(seg.get('text', '').strip())
            seg_start = float(seg.get('start', 0))
            seg_end = float(seg.get('end', 0))
            seg_logprob = seg.get('avg_logprob', 0.0)
        else:
            urdu_text = fix_unicode(seg.text.strip())
            seg_start = float(seg.start)
            seg_end = float(seg.end)
            seg_logprob = getattr(seg, 'avg_logprob', 0.0)

        if len(urdu_text) < 3:
            continue

        roman_text = transliterate(urdu_text)

        words_list = []
        for w in all_words:
            if isinstance(w, dict):
                w_start = float(w.get('start', 0))
                w_end = float(w.get('end', 0))
                word_text = fix_unicode(w.get('word', '').strip())
                prob = w.get('probability', 0.5)
            else:
                w_start = float(getattr(w, 'start', 0))
                w_end = float(getattr(w, 'end', 0))
                word_text = fix_unicode(getattr(w, 'word', '').strip())
                prob = getattr(w, 'probability', 0.5)

            if w_start >= seg_start and w_start < seg_end:
                if not word_text:
                    continue
                words_list.append({
                    'timestamp': fmt_time(w_start),
                    'word': word_text,
                    'word_confidence': round(prob * 100),
                    'status': word_status(prob)
                })

        output.append({
            'segment_start': fmt_time(seg_start),
            'segment_end': fmt_time(seg_end),
            'segment_avg_logprob': round(seg_logprob, 3),
            'urdu_sentence': urdu_text,
            'roman_sentence': roman_text,
            'words': words_list
        })

    return output