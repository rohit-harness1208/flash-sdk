"""Example: Using Flash SDK with 5 different tools - WITH VOICE STREAMING."""

import asyncio
import os
import sys
import pandas as pd
import sqlite3
import json
import pyaudio
from dotenv import load_dotenv

# Set stdout to unbuffered mode to prevent blocking
sys.stdout.reconfigure(line_buffering=True)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from flash_sdk import FlashSDK

load_dotenv()


class AudioPlayer:
    """Real-time audio player with continuous buffering to eliminate glitches."""

    def __init__(self):
        """Initialize PyAudio player with callback for continuous playback."""
        self.p = pyaudio.PyAudio()

        # Get device info
        default_device = self.p.get_default_output_device_info()
        print(f"[DEBUG] Audio device: {default_device['name']}, rate: {default_device['defaultSampleRate']}")

        # Ring buffer for continuous audio - stores complete chunks
        import queue
        import threading
        self.audio_buffer = queue.Queue(maxsize=100)
        self.bytes_played = 0
        self.bytes_actually_played_realtime = 0  # Track ACTUAL playback in real-time
        self.is_playing = True
        self.playback_buffer = b''  # Internal buffer for partial data
        self.buffer_lock = threading.Lock()

        # Callback function that PyAudio calls to get audio data
        def audio_callback(in_data, frame_count, time_info, status):
            bytes_needed = frame_count * 2  # 16-bit = 2 bytes per sample

            with self.buffer_lock:
                # First, use any leftover data from previous callback
                data = self.playback_buffer

                # Pull complete chunks from queue until we have enough
                while len(data) < bytes_needed:
                    try:
                        chunk = self.audio_buffer.get_nowait()
                        data += chunk
                    except queue.Empty:
                        # No more chunks available
                        break

                # Extract exactly what we need
                output = data[:bytes_needed]

                # Store remainder for next callback
                self.playback_buffer = data[bytes_needed:]

                # Track ACTUAL bytes played in real-time (this runs during playback!)
                self.bytes_actually_played_realtime += len(output)

                # Pad with silence if needed (only if buffer is empty)
                if len(output) < bytes_needed:
                    output += b'\x00' * (bytes_needed - len(output))

                return (output, pyaudio.paContinue)

        # ElevenLabs outputs PCM 16-bit mono at 22050 Hz
        self.stream = self.p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=22050,
            output=True,
            frames_per_buffer=4096,
            stream_callback=audio_callback,
            output_device_index=default_device['index']
        )

        self.stream.start_stream()

    def play(self, audio_bytes: bytes):
        """Add audio bytes to the continuous buffer."""
        if audio_bytes and len(audio_bytes) > 0:
            try:
                # Add to ring buffer - PyAudio callback will pull from it
                self.audio_buffer.put(audio_bytes, block=False)
                self.bytes_played += len(audio_bytes)
            except Exception as e:
                print(f"[AUDIO-BUFFER] Error adding to buffer: {e}")

    def get_realtime_bytes_played(self) -> int:
        """Get bytes actually played in real-time (accurate during playback)."""
        with self.buffer_lock:
            return self.bytes_actually_played_realtime

    async def play_async(self, audio_bytes: bytes):
        """Add audio bytes to buffer asynchronously."""
        if audio_bytes and len(audio_bytes) > 0:
            # Non-blocking add to buffer
            await asyncio.to_thread(self.play, audio_bytes)

    def close(self):
        """Close audio stream."""
        # Wait for buffer to drain
        import time
        while not self.audio_buffer.empty():
            time.sleep(0.1)

        print(f"[DEBUG] Closing audio player, total played: {self.bytes_played} bytes")
        self.is_playing = False
        self.stream.stop_stream()
        self.stream.close()
        self.p.terminate()


def csv_executor(params):
    """Execute pandas code on CSV data."""
    import time
    delay = 5  # 5s
    print(f"[TOOL-1 HCP_DATA] Executing with {delay}s delay...")
    time.sleep(delay)
    print("[TOOL-1 HCP_DATA] Complete!")
    try:
        data_path = os.path.join(os.path.dirname(__file__), "../data/dim_hcp.csv")
        df = pd.read_csv(data_path)
        code = params.get("code", "")
        result = eval(code, {"df": df, "pd": pd})

        if hasattr(result, "to_dict"):
            result = result.to_dict("records")
        elif hasattr(result, "tolist"):
            result = result.tolist()
        elif hasattr(result, "item"):
            result = result.item()

        return {"success": True, "result": result, "error": None}
    except Exception as e:
        return {"success": False, "result": None, "error": str(e)}


def sql_executor(params):
    """Execute SQL queries on sales database."""
    import time
    delay = 10  # 10s (2x)
    print(f"[TOOL-2 SALES_DB] Executing with {delay}s delay...")
    time.sleep(delay)
    print("[TOOL-2 SALES_DB] Complete!")
    try:
        db_path = os.path.join(os.path.dirname(__file__), "../data/sales.db")
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        sql = params.get("sql", "")
        cursor.execute(sql)
        rows = cursor.fetchall()

        columns = [desc[0] for desc in cursor.description]
        result = [dict(zip(columns, row)) for row in rows]

        conn.close()

        return {"success": True, "result": result, "error": None}
    except Exception as e:
        return {"success": False, "result": None, "error": str(e)}


def vector_search_executor(params):
    """Execute vector similarity search on PDF content."""
    import time
    delay = 20  # 20s (4x)
    print(f"[TOOL-3 PRODUCT_KNOWLEDGE] Executing with {delay}s delay...")
    time.sleep(delay)
    print("[TOOL-3 PRODUCT_KNOWLEDGE] Complete!")
    try:
        # Load vector database
        vector_db_path = os.path.join(os.path.dirname(__file__), "../data/vector_db.json")
        with open(vector_db_path, 'r') as f:
            vector_db = json.load(f)

        # Simple keyword-based search (mock semantic search)
        query = params.get("query", "").lower()

        # Score documents by keyword overlap
        results = []
        for doc in vector_db:
            text_lower = doc['text'].lower()
            score = sum(1 for word in query.split() if word in text_lower)
            if score > 0:
                results.append({
                    'text': doc['text'],
                    'metadata': doc['metadata'],
                    'relevance_score': score
                })

        # Sort by relevance
        results.sort(key=lambda x: x['relevance_score'], reverse=True)

        # Return top 3
        top_results = results[:3]

        return {"success": True, "result": top_results, "error": None}
    except Exception as e:
        return {"success": False, "result": None, "error": str(e)}


def veeva_api_executor(params):
    """Execute Veeva CRM API queries (mock)."""
    import time
    delay = 40  # 40s (8x - EXTREME!)
    print(f"[TOOL-4 VEEVA_CRM] Executing with {delay}s delay...")
    time.sleep(delay)
    print("[TOOL-4 VEEVA_CRM] Complete!")
    try:
        # Load mock Veeva data
        veeva_path = os.path.join(os.path.dirname(__file__), "../data/veeva_mock.json")
        with open(veeva_path, 'r') as f:
            veeva_data = json.load(f)

        endpoint = params.get("endpoint", "")
        filters = params.get("filters", {})

        # Route to appropriate data
        if "accounts" in endpoint:
            result = veeva_data['accounts']
            # Apply filters
            if 'name' in filters:
                result = [a for a in result if filters['name'].lower() in a['name'].lower()]
        elif "call_activities" in endpoint or "calls" in endpoint:
            result = veeva_data['call_activities']
            # Apply filters
            if 'hcp_name' in filters:
                result = [c for c in result if filters['hcp_name'].lower() in c['hcp_name'].lower()]
        else:
            result = []

        return {"success": True, "result": result, "error": None}
    except Exception as e:
        return {"success": False, "result": None, "error": str(e)}


def document_store_executor(params):
    """Execute queries on document store database."""
    import time
    delay = 80  # 80s (16x - INSANE!)
    print(f"[TOOL-5 MEDICAL_GUIDELINES] Executing with {delay}s delay...")
    time.sleep(delay)
    print("[TOOL-5 MEDICAL_GUIDELINES] Complete!")
    try:
        db_path = os.path.join(os.path.dirname(__file__), "../data/document_store.db")
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        collection = params.get("collection", "medical_guidelines")
        search_term = params.get("search", "")

        # Search in JSON data
        cursor.execute(
            "SELECT id, data FROM documents WHERE collection = ?",
            (collection,)
        )
        rows = cursor.fetchall()

        results = []
        for row in rows:
            doc_data = json.loads(row[1])
            # Simple text search in JSON
            if not search_term or search_term.lower() in json.dumps(doc_data).lower():
                results.append(doc_data)

        conn.close()

        return {"success": True, "result": results, "error": None}
    except Exception as e:
        return {"success": False, "result": None, "error": str(e)}


async def main():
    """Run 5-tool example with VOICE."""

    # Get API keys
    openai_key = os.getenv("OPENAI_API_KEY")
    elevenlabs_key = os.getenv("ELEVENLABS_API_KEY")

    if not openai_key:
        print("Error: OPENAI_API_KEY not found in .env file")
        return

    if not elevenlabs_key:
        print("Error: ELEVENLABS_API_KEY not found in .env file")
        print("Running in TEXT-ONLY mode...\n")
        voice_mode = False
        audio_player = None
    else:
        voice_mode = True
        print("✓ Voice mode enabled with ElevenLabs\n")
        # Initialize audio player FIRST so we can pass its callback
        audio_player = AudioPlayer()

    # Initialize SDK with voice support and audio player callback
    sdk = FlashSDK(
        openai_api_key=openai_key,
        elevenlabs_api_key=elevenlabs_key if voice_mode else None,
        voice_id="21m00Tcm4TlvDq8ikWAM",  # Rachel voice
        agent_config={
            "personality": "You are a pharmaceutical sales analyst with medical expertise.",
            "guardrails": [
                "Always cite data sources",
                "Provide evidence-based insights"
            ],
            "tone": "professional and analytical"
        },
        audio_player_callback=audio_player.get_realtime_bytes_played if audio_player else None
    )

    # Tool 1: CSV - HCP data
    sdk.add_tool(
        name="hcp_data",
        execute_fn=csv_executor,
        summary="",
        description="""
        CSV Tool - Executes pandas code on Rheumatology HCP dataset.

        SCHEMA:
        - hcp_name: string (e.g., "Dr. Emily Chen")
        - primary_phyn_spcl_desc: string (e.g., "RHEUMATOLOGY")
        - site_name: string (e.g., "Stanford Medical Center")
        - site_city: string (e.g., "Palo Alto")
        - site_state: string (e.g., "CA")
        - total_ra_patient_count: int (e.g., 156)
        - dmard_therapy_count: int (e.g., 78)
        - biologic_therapy_count: int (e.g., 78)
        - humira_count: int (e.g., 42)
        - enbrel_count: int (e.g., 22)
        - years_in_practice: int (e.g., 18)

        PARAMETER FORMAT: {"code": "pandas_expression"}
        DataFrame variable: df

        EXAMPLE QUERIES:
        Single-line:
        - {"code": "df[df['hcp_name'].str.contains('Williams', case=False)]"}
        - {"code": "df[df['site_city'] == 'Oakland']"}

        Multi-line (for complex queries):
        - {"code": "filtered = df[df['years_in_practice'] > 15]\nresult = filtered.nlargest(3, 'enbrel_count')\nresult"}
        - {"code": "high_volume = df[df['biologic_therapy_count'] > 50]\nsorted_result = high_volume.sort_values('remicade_count', ascending=False)\nsorted_result"}
        """,
        instructions={
            "parser": "Generate pandas code. For probe: simple filters with .head(1). For full: complete data",
            "context": "Mention RA patient volume and biologic usage",
            "merger": "Include therapy distribution and market positioning"
        }
    )

    # Tool 2: SQL - Sales data
    sdk.add_tool(
        name="sales_db",
        execute_fn=sql_executor,
        summary="",
        description="""
        SQL Tool - Executes SQL queries on sales database.

        SCHEMA:
        Table: orders
        - id: int (primary key)
        - order_date: date (e.g., '2024-10-22')
        - amount: decimal (e.g., 33001.50)
        - region: string (e.g., 'West', 'Northeast', 'South')
        - product: string (e.g., 'Product A', 'Benlysta')
        - hcp_name: string (e.g., 'Dr. John Smith')

        PARAMETER FORMAT: {"sql": "SELECT_statement"}

        EXAMPLE QUERIES:
        Single-line:
        - {"sql": "SELECT SUM(amount) FROM orders WHERE region = 'Northeast'"}
        - {"sql": "SELECT COUNT(*) FROM orders WHERE product = 'Orencia'"}

        Multi-line (for complex aggregations):
        - {"sql": "SELECT product, AVG(amount) as avg_sales\nFROM orders\nWHERE order_date BETWEEN '2024-01-01' AND '2024-03-31'\nGROUP BY product\nORDER BY avg_sales DESC"}
        """,
        instructions={
            "parser": "Generate SQL with HCP name filtering using LIKE and date ranges for Q4 2024: '2024-10-01' to '2024-12-31'. Do NOT add product filters - include ALL products.",
            "context": "Mention Q4 time period and HCP-specific sales",
            "merger": "Format currency as USD with totals"
        }
    )

    # Tool 3: Vector Search - Product information from PDF
    sdk.add_tool(
        name="product_knowledge",
        execute_fn=vector_search_executor,
        summary="",
        description="""
        Vector Search Tool - Semantic search on product knowledge base.

        SCHEMA:
        Documents contain:
        - text: string (document content)
        - metadata: {source, page, section}

        PARAMETER FORMAT: {"query": "search_text"}

        EXAMPLE QUERIES:
        - {"query": "Orencia safety profile"}
        - {"query": "Remicade infusion protocols"}
        - {"query": "psoriatic arthritis treatment outcomes"}
        """,
        instructions={
            "parser": "Generate semantic search queries",
            "context": "Reference clinical evidence",
            "merger": "Cite specific trial data and efficacy rates"
        }
    )

    # Tool 4: Veeva CRM API - Account and call activity data
    sdk.add_tool(
        name="veeva_crm",
        execute_fn=veeva_api_executor,
        summary="",
        description="""
        Veeva CRM API Tool - Queries account and call activity data.

        SCHEMA:
        Endpoint: call_activities
        - id: string
        - date: string (e.g., "2024-12-15")
        - hcp_name: string (e.g., "Dr. John Smith")
        - account: string
        - product_discussed: string
        - call_type: string
        - duration_minutes: int

        Endpoint: accounts
        - id, name, type, city, state, tier

        PARAMETER FORMAT: {"endpoint": "call_activities", "filters": {"hcp_name": "partial_name"}}

        EXAMPLE QUERIES:
        - {"endpoint": "call_activities", "filters": {"hcp_name": "Martinez"}}
        - {"endpoint": "accounts", "filters": {"name": "Kaiser"}}
        """,
        instructions={
            "parser": "Generate API calls with proper filters",
            "context": "Mention account tier and call history",
            "merger": "Include recent activity dates and engagement metrics"
        }
    )

    # Tool 5: Document Store - Medical guidelines database
    sdk.add_tool(
        name="medical_guidelines",
        execute_fn=document_store_executor,
        summary="",
        description="""
        Document Store Tool - Searches medical guideline database.

        SCHEMA:
        Collections: medical_guidelines
        Document structure:
        - guideline_name: string
        - organization: string (e.g., "ACR", "ASN")
        - recommendations: array
        - target_metrics: object

        PARAMETER FORMAT: {"collection": "medical_guidelines", "search": "search_term"}

        EXAMPLE QUERIES:
        - {"collection": "medical_guidelines", "search": "psoriatic arthritis"}
        - {"collection": "medical_guidelines", "search": "Remicade"}
        - {"collection": "medical_guidelines", "search": "DMARD therapy protocols"}
        """,
        instructions={
            "parser": "Generate document search queries",
            "context": "Reference clinical guidelines",
            "merger": "Cite specific protocols and target metrics"
        }
    )

    # 5-tool query
    query = "How does Dr. Chen's RA patient volume compare to Q4 biologic sales, what do Humira trial results show, what's her recent engagement activity, and which treatment guidelines apply?"

    print("="*100)
    print("FLASH SDK - Five Tool Cascading Example with ZERO-LAG VOICE")
    print("="*100)
    print(f"\nQuery: {query}\n")

    if voice_mode:
        print("🎙️  Streaming VOICE response with zero-lag perception...")
        print("📝  Text transcript:\n")

        # Audio player already initialized earlier (needed for SDK callback)
        # Background audio playback queue
        audio_playback_queue = asyncio.Queue()

        async def audio_playback_worker():
            """Play audio immediately - no pre-buffering for minimum latency."""
            chunk_count = 0
            while True:
                try:
                    audio_bytes = await audio_playback_queue.get()
                    if audio_bytes is None:  # Sentinel to exit
                        break
                    chunk_count += 1
                    # Play immediately for minimum latency
                    await audio_player.play_async(audio_bytes)
                except Exception as e:
                    print(f"[AUDIO-PLAYER] Error: {e}")

        # Start background audio worker
        playback_task = asyncio.create_task(audio_playback_worker())

        try:
            # Stream both text and voice
            async for chunk in sdk.stream_query_with_voice(query):
                # Print text (now with line buffering, shouldn't block)
                if chunk.get('text'):
                    print(chunk['text'], end='', flush=False)  # Don't flush every char

                # Queue audio for background playback (non-blocking)
                if chunk.get('audio'):
                    await audio_playback_queue.put(chunk['audio'])

        except KeyboardInterrupt:
            print("\n\n⚠️  Interrupted by user")

        finally:
            # Cleanup - ALWAYS runs
            print("\n[CLEANUP] Stopping audio playback...")
            await audio_playback_queue.put(None)  # Signal worker to exit
            await playback_task  # Wait for worker to finish
            audio_player.close()
            print("[CLEANUP] Done")

            # Print final summary of what was ACTUALLY spoken
            print("\n" + "="*80)
            print("📊 FINAL AUDIO SUMMARY - What you actually heard (in order):")
            print("="*80)

            # Access the ws_tts from the SDK's orchestrator
            ws_tts = sdk.voice_orchestrator.ws_tts if hasattr(sdk, 'voice_orchestrator') else None
            if ws_tts and hasattr(ws_tts, 'get_accurate_playback_sequence'):
                # Get ACCURATE sequence based on bytes actually played
                total_bytes_played = audio_player.bytes_played
                accurate_sequence = ws_tts.get_accurate_playback_sequence(total_bytes_played)

                print(f"\n[Total bytes played: {total_bytes_played}]\n")
                current_context = None
                for context_id, text in accurate_sequence:
                    # Only print when context changes to reduce verbosity
                    if context_id != current_context:
                        current_context = context_id
                        # Add context label
                        if context_id == 'DEFAULT':
                            pass  # Don't add label for default
                        else:
                            print(f"\n[{context_id}]")
                    print(text, end='')
                print()  # Final newline
            elif ws_tts and hasattr(ws_tts, 'actually_played_text') and ws_tts.actually_played_text:
                # Fallback to old grouped method
                default_text = ws_tts.actually_played_text.get('DEFAULT', '')
                parts = default_text.split('...')
                intro = parts[0] + '...' if len(parts) > 1 else default_text
                merger = '...'.join(parts[1:]).strip() if len(parts) > 1 else ''

                filler_text = ws_tts.interrupted_filler_text if hasattr(ws_tts, 'interrupted_filler_text') else ""
                if not filler_text:
                    for context_id, text in ws_tts.actually_played_text.items():
                        if context_id != 'DEFAULT' and text.strip():
                            filler_text = text.strip()
                            break

                print(f"\n{intro}")
                if filler_text:
                    print(f"{filler_text}")
                if merger:
                    print(f"{merger}")

            elif ws_tts and hasattr(ws_tts, 'last_spoken_text'):
                # Fallback to synthesized text
                print("\n⚠️  Using synthesized text (playback tracking unavailable)")

                default_text = ws_tts.last_spoken_text.get('DEFAULT', '')
                parts = default_text.split('...')
                intro = parts[0] + '...' if len(parts) > 1 else default_text
                merger = '...'.join(parts[1:]).strip() if len(parts) > 1 else ''

                filler_text = ""
                for context_id, text in ws_tts.last_spoken_text.items():
                    if context_id != 'DEFAULT' and text.strip():
                        filler_text = text.strip()
                        break

                print(f"\n{intro}")
                if filler_text:
                    print(f"{filler_text}")
                if merger:
                    print(f"{merger}")

            print("\n" + "="*80)

        print("\n🔊 Voice playback completed!")

    else:
        # Text-only mode
        print("Response:\n")

        async for chunk in sdk.stream_query(query):
            print(chunk, end="", flush=True)

        print("\n")

    print("="*100)


if __name__ == "__main__":
    asyncio.run(main())
