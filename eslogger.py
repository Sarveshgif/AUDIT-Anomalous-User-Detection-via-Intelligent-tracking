import sys
import json

def process_eslogger_stream():
    # --- Configuration ---
    OUTPUT_FILE = "user_behavior_dataset.jsonl"
    MAX_GB = 10
    MAX_BYTES = MAX_GB * 1024 * 1024 * 1024  # 10 GB limit
    UPDATE_INTERVAL_MB = 100                 # Print update every 100 MB
    UPDATE_INTERVAL_BYTES = UPDATE_INTERVAL_MB * 1024 * 1024

    bytes_written = 0
    last_update_bytes = 0

    print(f"[*] Starting eslogger stream processing...")
    print(f"[*] Output targeting: {OUTPUT_FILE} (Max Size: {MAX_GB}GB)")

    # Open in 'append' mode so we don't overwrite existing datasets on restart
    with open(OUTPUT_FILE, 'a') as outfile:
        # sys.stdin allows us to pipe eslogger directly into this script
        for line_number, raw_line in enumerate(sys.stdin, start=1):
            try:
                # 1. Parse the JSON line
                raw_event = json.loads(raw_line)
                
                # 2. Filter: Drop system noise (euid < 500)
                euid = raw_event['process']['audit_token']['euid']
                if euid < 500:
                    continue
                
                # 3. Extract the Core Anchors
                event_type = raw_event.get('event_type')
                
                # Base dictionary payload
                flattened_event = {
                    "timestamp": raw_event.get('time'),
                    "event_id": event_type,
                    "euid": euid,
                    "pid": raw_event['process']['audit_token']['pid'],
                    "ppid": raw_event['process']['ppid'],
                    "session_id": raw_event['process']['audit_token']['asid'],
                    "actor_path": raw_event['process']['executable']['path'],
                    "target_path": None # Populated dynamically below
                }

                # 4. Dynamically extract target path based on event type
                event_data = raw_event.get('event', {})
                if event_type == 11 and 'fork' in event_data:  # fork
                    flattened_event['target_path'] = event_data['fork']['child']['executable']['path']
                elif event_type == 43 and 'lookup' in event_data:  # lookup
                    flattened_event['target_path'] = event_data['lookup'].get('relative_target')
                elif event_type == 2 and 'open' in event_data: # open (example)
                    # For file operations, you extract the target file path
                    # eslogger schema puts this in different places depending on macOS version, usually event.open.file.path
                    flattened_event['target_path'] = event_data['open'].get('file', {}).get('path')

                # 5. Format to JSONL (JSON Lines) and encode to bytes
                out_line = json.dumps(flattened_event) + '\n'
                out_bytes = out_line.encode('utf-8')
                line_size = len(out_bytes)

                # 6. Check constraints BEFORE writing
                if bytes_written + line_size > MAX_BYTES:
                    print(f"\n[!] Reached maximum file size limit of {MAX_GB}GB. Halting ingestion.")
                    break

                # 7. Write and update counters
                outfile.write(out_line)
                bytes_written += line_size

                # 8. Provide terminal updates
                if bytes_written - last_update_bytes >= UPDATE_INTERVAL_BYTES:
                    mb_written = bytes_written / (1024 * 1024)
                    print(f"[*] Update: Filtered and wrote {mb_written:.2f} MB of human-signal data...")
                    last_update_bytes = bytes_written

            except json.JSONDecodeError:
                continue # Skip malformed lines from stdout
            except KeyError:
                # If a log is missing a required key (like euid), it's malformed or not an ES log. Skip.
                continue
            except KeyboardInterrupt:
                print("\n[!] Gracefully exiting due to manual interrupt.")
                break

# Make sure there are TWO underscores before and after name and main
if __name__ == "__main__":
    process_eslogger_stream()