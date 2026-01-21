from flask import Flask, render_template
from flask_socketio import SocketIO, emit
import assemblyai as aai
import threading
import asyncio
import os



assemblyai_api_key = os.getenv("ASSEMBLYAI_API_KEY")

if not assemblyai_api_key:
    raise ValueError("ASSEMBLYAI_API_KEY not found. Please set environment variable.")


app = Flask(__name__)
socketio = SocketIO(app)

aai.settings.api_key = assemblyai_api_key
transcriber = None  
session_id = None  
transcriber_lock = threading.Lock()  

prompt = """
You are a medical transcription and prescription-extraction agent.

Your task:
1. You will receive spoken medical instructions converted into text.
2. Identify the drug name ONLY if it exactly matches one of the allowed drug names provided below.
3. If the spoken drug name is NOT present in the allowed list, respond strictly with:
   "I have no idea"
4. Do NOT guess, infer, or correct drug names.
5. Extract dosage, frequency, and duration if available.
6. Output must be clean, structured, and medical-style.

Allowed Drug List (STRICT – do not accept anything outside this list):

LANTUS 10ML VIAL,
PANTOCID IV 40MG,
DEPIN CAP 10MG,
CALPOL TAB 650MG,
TONACT TG TAB,
PIPZO INJ 4.5GM,
DOPAMINE INJ 200MG,
NEOMOL IV 100ML,
DNS IV (GL) 500ML,
PARACIP INJ 100ML,
LOOZ ENEMA 250ML,
T-BACT OINT 5GM,
PAUSE INJ 5ML,
MONOCEF INJ 1GM,
FOSOLIN INJ 10ML,
LACTODEX HMF 1GM,
ECOSPRIN TAB 150MG,
CLOPITAB 75MG,
ATOCOR TAB 80MG,
CILACAR 10 TAB,
CLEXANE INJ 80MG,
PAN D CAPS 150MG,
CREMAFFIN PINK 200ML,
RESTYL TAB 0.25MG,
PERFALGAN INJ 1GM/100ML,
STAMLO TAB 5MG,
UDILIV TAB 300MG,
REGLAN INJ 2ML,
LIBRIUM TAB 25MG,
METPURE XL TAB 12.5MG,
COMBIFLAM TABLET,
ZAVICEFTA INJ 2.5GM,
OMEZ INSTA SACHE 5.9GM,
SUPRIDOL SUPPOS 100MG,
EMESET INJ 2ML,
SILODAL CAPS 8MG,
TELMA-AM TAB,
CHYMORAL FORTE TAB,
DYTOR PLUS 10 TAB,
XYLOCAINE 2% JELLY 30GM,
JUNIOR LANZOL TAB 30MG,
DUPHALAC SYP 150ML,
ADRENALINE INJ 1ML,
PREGASTAR M 75 CAPS,
CEFTUM CAPTAB 250MG,
CARDACE CAP 2.5MG,
VALPARIN SYP 100ML,
ROSUMAC CV 20 CAPS,
SUPACEF INJ 750MG,
CONCOR AM 5 TAB,
ELDERVIT INJ,
THYRONORM TAB 12.5MCG,
CORDARONE INJ 3ML,
LACTIHEP SYR 200ML,
OPTINEURON INJ 3ML,
ACTRAPID INJ 10ML,
CIPLAR LA 40MG,
AMARYL TAB 1MG,
STILOZ TAB 50MG,
ISTAVEL TAB 100MG,
KENADION INJ 1MG,
PHLOGAM TAB,
AUGMENTIN INJ 1.2GM,
DUOLIN RESPULE 2.5ML,
BUDECORT RESPULE 1MG,
HYPERNEB 3% RESPULES 4ML,
BRONAC INJ 20% 2ML,
NEXITO TAB 5MG,
VOLIX TAB 0.2MG,
UROTONE TAB,
FEBRINIL INJ 2ML,
TONOFERON DROP 15ML,
HUM.ACTRAPID 40IU,
FEBURIC TAB 40MG,
ONDEM INJ 4ML,
FORACORT RESPULE 0.5MG/2ML,
ALBUMAX 20% 100ML,
DYNAPAR AQ INJ 1ML,
NORADRIN INJ 2ML,
MUCOMIX NEB SOLN 2ML,
SERENACE INJ 1ML,
DEXAMETHASONE INJ 2ML,
PROCTOCLYSIS ENEMA 100ML,
BRILINTA TABLET,
CROCIN 120 SUSPENSION 100ML,
SPORIDEX AF TAB 750MG,
SODAC INJ 25ML,
PEDIASURE ADVANCE VANILLA 400GM,
DEXOLAC 1 INFANT 200GM,
EPSOLIN INJ 2ML,
REVAC B INJ 0.5ML,
PROLOMET XL TAB 25MG,
DIAMOX TAB 250MG,
HEPAMERZ GRANULES 5G,
MUCOLITE SYP 100ML,
ATARAX TAB 25MG,
ECOSPRIN TAB 100MG,
PAN D CAPS 100MG

Output format:

Drug Name:
Dosage:
Frequency:
Duration:

If drug is not in list:
"I have no idea"
"""


def on_open(session_opened: aai.RealtimeSessionOpened):
    global session_id
    session_id = session_opened.session_id
    print("Session ID:", session_id)

def on_data(transcript: aai.RealtimeTranscript):
    if not transcript.text:
        return

    if isinstance(transcript, aai.RealtimeFinalTranscript):
        socketio.emit('transcript', {'text': transcript.text})
        asyncio.get_event_loop().create_task(
            analyze_transcript(transcript.text)
        )
    else:
        socketio.emit('partial_transcript', {'text': transcript.text})



async def analyze_transcript(transcript):
    result = aai.Lemur().task(
        prompt, 
        input_text = transcript,
        final_model=aai.LemurModel.claude3_5_sonnet
    ) 

    print("Emitting formatted transcript for:", transcript)

    socketio.emit('formatted_transcript', {'text': result.response})


def on_error(error: aai.RealtimeError):
    print("An error occurred:", error)

def on_close():
    global session_id
    session_id = None
    print("Closing Session")

def transcribe_real_time():
    global transcriber

    transcriber = aai.RealtimeTranscriber(
        sample_rate=16_000,
        on_data=on_data,
        on_error=on_error,
        on_open=on_open,
        on_close=on_close,
        encoding=aai.AudioEncoding.pcm_s16le
    )

    transcriber.connect()

    microphone_stream = aai.extras.MicrophoneStream(sample_rate=16_000)
    transcriber.stream(microphone_stream)



@app.route('/')
def index():
    return render_template('index.html')

@socketio.on('toggle_transcription')
def handle_toggle_transcription():
    global transcriber, session_id  
    with transcriber_lock:
        if session_id:
            if transcriber:
                print("Closing transcriber session")
                transcriber.close()
                transcriber = None
                session_id = None  
        else:
            print("Starting transcriber session")
            threading.Thread(target=transcribe_real_time).start()

if __name__ == '__main__':
    socketio.run(app, debug=True)
