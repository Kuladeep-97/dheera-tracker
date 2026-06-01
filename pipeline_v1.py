import cv2
import json
import numpy as np
import os
from ultralytics import YOLO

input_video = "/content/input.avi" if os.path.exists("/content/input.avi") else "input.avi"
ports_json = "ports.json"
model_path = "best.pt"
output_video = "output_analytics_v1.mp4"
csv_log = "analytics_v1.csv"

# Configuration
START_FRAME = 0 
MAX_FRAMES = float('inf')  
INTERSECTION_THRESHOLD = 50  
PANEL_WIDTH = 450  

# SOP Adherence Configuration
MOTION_THRESHOLD_PX = 15    # Lowered to catch fine motor tasks (fingers moving) on large arms
STATIC_TIME_SEC = 3.0       # Increased to prevent false IDLE during slow operations
MAX_REACH_DISTANCE = 250    # Greatly increased to prevent tracking loss when tracker drifts
MIN_GLOVE_AREA_PX = 100     # Lowered back to 100 to catch tiny slivers of the glove against blue suit

# Session Tracking
SESSION_GRACE_PERIOD_SEC = 5.0  # Increased to 5s to bridge tracking gaps caused by the blue suit
MIN_SESSION_DURATION_SEC = 1.0  # Filters out sub-second noise and glitches

# Vibrant High-Contrast BGR Color Palette
PORT_COLORS = {
    "port_1": (0, 0, 255),       # Red
    "port_2": (0, 255, 0),       # Green
    "port_3": (255, 0, 0),       # Pure Blue
    "port_4": (0, 255, 255),     # Yellow
    "port_5": (255, 0, 255),     # Magenta
    "port_6": (0, 165, 255),     # Orange
    "port_7": (200, 255, 100),   # Lime Green
    "port_8": (255, 255, 0)      # Cyan
}

print("Initializing Advanced Analytics Pipeline V9 (Contiguous Physical Sessions)...")

if not os.path.exists(model_path):
    print(f"ERROR: Model {model_path} not found.")
    exit(1)
if not os.path.exists(ports_json):
    print(f"ERROR: {ports_json} not found.")
    exit(1)

model = YOLO(model_path)

cap = cv2.VideoCapture(input_video)
cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)
fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0 or fps != fps: fps = 30.0
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

out_width = width + PANEL_WIDTH
writer = cv2.VideoWriter(output_video, cv2.VideoWriter_fourcc(*'mp4v'), fps, (out_width, height))

with open(ports_json, 'r') as f:
    ports_data = json.load(f)

print(f"Loaded {len(ports_data)} ports. Precomputing spatial masks...")
fixed_port_masks = {}
port_centroids = {}
for port_name, coords in ports_data.items():
    mask = np.zeros((height, width), dtype=np.uint8)
    pts = np.array(coords, dtype=np.int32)
    cv2.fillPoly(mask, [pts], 255)
    fixed_port_masks[port_name] = mask
    
    pM = cv2.moments(pts)
    if pM["m00"] != 0:
        pcx = int(pM["m10"] / pM["m00"])
        pcy = int(pM["m01"] / pM["m00"])
    else:
        pcx, pcy = pts[0][0], pts[0][1]
    port_centroids[port_name] = (pcx, pcy)

csv_f = open(csv_log, "w")
csv_f.write("Action,In_Time,Out_Time,Active_Duration,Idle_Duration,Glove_ID,Active_Port,Intervention_Num,Status\n")

print(f"Processing video from frame {START_FRAME} to {MAX_FRAMES}...")
frame_count = START_FRAME

# State Trackers
next_glove_id = 1
tracked_gloves = {} # Maps g_id -> (cx, cy)
glove_motion_state = {} 
active_sessions = {}      # KEYED BY PORT_NAME NOW to ensure continuous tracking
intervention_counters = {} # Maps port_name -> int
completed_sessions = []
# Temporal Polygon Persistence State
port_polygon_history = {} # Maps port_name -> {"poly": array, "frames_missed": int, "color": tuple}

import math

while True:
    ret, frame = cap.read()
    if not ret or frame_count >= MAX_FRAMES:
        break
        
    timestamp = frame_count / fps
    # Switched back to predict() to bypass ByteTrack dropping valid occlusion masks
    results = model.predict(frame, conf=0.15, retina_masks=True, verbose=False)[0]
    
    overlay = frame.copy()
    glove_polygons = []
    current_gloves = []
    
    if results.masks is not None:
        for i, mask_xy in enumerate(results.masks.xy):
            poly = np.array(mask_xy, dtype=np.int32)
            
            # 1. Filter out tiny hallucinations
            if cv2.contourArea(poly) < MIN_GLOVE_AREA_PX:
                continue
                
            M = cv2.moments(poly)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            else:
                cx, cy = poly[0][0], poly[0][1]

            current_gloves.append((cx, cy, poly))

    # 2. Custom Centroid Tracker
    new_tracked_gloves = {}
    glove_ids = []
    
    for (cx, cy, poly) in current_gloves:
        best_id = None
        min_dist = 100 # max pixel jump allowed between frames
        for t_id, (t_cx, t_cy) in tracked_gloves.items():
            dist = math.hypot(cx - t_cx, cy - t_cy)
            if dist < min_dist:
                min_dist = dist
                best_id = t_id
        
        if best_id is not None:
            g_id = best_id
            del tracked_gloves[best_id]
        else:
            g_id = next_glove_id
            next_glove_id += 1
            
        new_tracked_gloves[g_id] = (cx, cy)
        glove_ids.append(g_id)
        glove_polygons.append(poly)
        
        # 3. Motion State Logic
        if g_id not in glove_motion_state:
            glove_motion_state[g_id] = {"last_cx": cx, "last_cy": cy, "last_moved_time": timestamp, "is_moving": True}
        else:
            state = glove_motion_state[g_id]
            dist = math.hypot(cx - state["last_cx"], cy - state["last_cy"])
            
            if dist > MOTION_THRESHOLD_PX:
                state["last_cx"] = cx
                state["last_cy"] = cy
                state["last_moved_time"] = timestamp
                state["is_moving"] = True
            else:
                if (timestamp - state["last_moved_time"]) > STATIC_TIME_SEC:
                    state["is_moving"] = False
                else:
                    state["is_moving"] = True

    tracked_gloves = new_tracked_gloves

    # 4. Simplified Port Assignment Logic (Ignoring tracker ID history to prevent drops during occlusion ID swaps)
    current_frame_glove_ports = {}
    occupied_ports = set()
    
    for g_id, poly in zip(glove_ids, glove_polygons):
        glove_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(glove_mask, [poly], 255)
        
        best_port = None
        max_overlap = INTERSECTION_THRESHOLD
        
        # Pass 1: Physical Overlap
        for port_name, mask in fixed_port_masks.items():
            overlap = cv2.bitwise_and(mask, glove_mask)
            overlap_count = cv2.countNonZero(overlap)
            
            if overlap_count > max_overlap:
                max_overlap = overlap_count
                best_port = port_name
                
        # Pass 2: Distance Fallback if no overlap
        if not best_port:
            min_dist = float('inf')
            pts = poly.reshape(-1, 2)
            
            for port_name, (pcx, pcy) in port_centroids.items():
                dists = np.sqrt((pts[:, 0] - pcx)**2 + (pts[:, 1] - pcy)**2)
                dist = np.min(dists)
                
                # STICKY PORT LOGIC: Heavily favor ports that are already active!
                if port_name in active_sessions:
                    dist = dist * 0.2
                    
                if dist < min_dist:
                    min_dist = dist
                    best_port = port_name
                    
            if min_dist > MAX_REACH_DISTANCE * 2:
                best_port = None
                
        if best_port:
            current_frame_glove_ports[g_id] = best_port
            occupied_ports.add(best_port) 


    # Render Gloves
    current_active_gloves = set() # (best_port, g_id)
    current_static_gloves = set() 
    
    for g_id, poly in zip(glove_ids, glove_polygons):
        best_port = current_frame_glove_ports.get(g_id)
        if best_port:
            is_moving = glove_motion_state.get(g_id, {}).get("is_moving", True)
            if is_moving:
                current_active_gloves.add((best_port, g_id))
                color = PORT_COLORS.get(best_port, (0, 255, 0))
                cv2.fillPoly(overlay, [poly], color)
            else:
                current_static_gloves.add((best_port, g_id))
                base_color = PORT_COLORS.get(best_port, (0, 255, 0))
                dim_color = (int(base_color[0]*0.4), int(base_color[1]*0.4), int(base_color[2]*0.4))
                cv2.fillPoly(overlay, [poly], dim_color)
        else:
            cv2.fillPoly(overlay, [poly], (200, 200, 200)) 
            
    # Session Logic (Keyed by PORT NAME - Continuous Physical Presence with Grace Period)
    current_occupied_ports = set(current_frame_glove_ports.values())
    
    ended_ports = []
    for session_port, session in active_sessions.items():
        if session_port not in current_occupied_ports:
            # Glove is missing from port. Check grace period.
            if (timestamp - session["last_seen"]) > SESSION_GRACE_PERIOD_SEC:
                session["end_time"] = session["last_seen"]
                
                # Filter out tiny sub-second glitches
                if session["total_duration"] >= MIN_SESSION_DURATION_SEC:
                    status = "IDLE" if session["idle_duration"] > session["active_duration"] else "ACTIVE"
                    completed_sessions.insert(0, session)
                    csv_f.write(f"COMPLETE,{session['start_time']:.2f},{session['end_time']:.2f},{session['active_duration']:.2f},{session['idle_duration']:.2f},{session['glove_id']},{session_port},{session['intervention_num']},{status}\n")
                ended_ports.append(session_port)
            else:
                # Glove is temporarily missing (e.g. blocked by blue suit)
                # Since it's in the grace period, we assume it is still actively working!
                session["active_duration"] += (timestamp - session["last_timestamp"])
                session["last_timestamp"] = timestamp 
                session["total_duration"] = session["active_duration"] + session["idle_duration"]
                
                # Increment missing frames for temporal persistence fade-out
                if session_port in port_polygon_history:
                    port_polygon_history[session_port]["frames_missed"] += 1
        else:
            # Glove is currently in port
            session["last_seen"] = timestamp
            
            # Update glove ID in case tracker switched IDs
            g_ids = [g for g, p in current_frame_glove_ports.items() if p == session_port]
            
            if g_ids:
                # Store the actual polygon for temporal persistence (anti-flicker) rendering
                idx = glove_ids.index(g_ids[0])
                poly = glove_polygons[idx]
                port_polygon_history[session_port] = {"poly": poly, "frames_missed": 0, "color": PORT_COLORS.get(session_port, (0, 255, 0))}
                
                # Force strictly port number
                g_id_str = session_port.split('_')[-1]
                session["glove_id"] = g_id_str
                
                # Distinguish between active moving time and idle resting time
                is_moving = any(glove_motion_state.get(g, {}).get("is_moving", True) for g in g_ids)
                if is_moving:
                    session["active_duration"] += (timestamp - session["last_timestamp"])
                else:
                    session["idle_duration"] += (timestamp - session["last_timestamp"])
                    
            session["last_timestamp"] = timestamp
            session["total_duration"] = session["active_duration"] + session["idle_duration"]
                
    for p in ended_ports:
        del active_sessions[p]
        
    for port_name in current_occupied_ports:
        if port_name not in active_sessions:
            intervention_counters[port_name] = intervention_counters.get(port_name, 0) + 1
            inv_num = intervention_counters[port_name]
            
            g_ids = [g for g, p in current_frame_glove_ports.items() if p == port_name]
            # Use the port number strictly as the Glove ID
            g_id_str = port_name.split('_')[-1]
            
            active_sessions[port_name] = {
                "port_name": port_name,
                "glove_id": g_id_str,
                "start_time": timestamp,
                "last_seen": timestamp,
                "last_timestamp": timestamp,
                "active_duration": 0.0,
                "idle_duration": 0.0,
                "total_duration": 0.0,
                "intervention_num": inv_num
            }
            
    active_ports_only = {p for p, g in current_active_gloves}
    static_ports_only = {p for p, g in current_static_gloves}
    
    # Synchronize UI with session state (so Grace Period ports remain visually ACTIVE)
    for session_port in active_sessions:
        if session_port not in active_ports_only and session_port not in static_ports_only:
            active_ports_only.add(session_port)
            
    for port_name, coords in ports_data.items():
        port_poly = np.array(coords, dtype=np.int32)
        if port_name in active_ports_only:
            color = PORT_COLORS.get(port_name, (0, 255, 0))
            cv2.fillPoly(overlay, [port_poly], color)
        elif port_name in static_ports_only:
            base_color = PORT_COLORS.get(port_name, (0, 255, 0))
            dim_color = (int(base_color[0]*0.3), int(base_color[1]*0.3), int(base_color[2]*0.3))
            cv2.fillPoly(overlay, [port_poly], dim_color)
        else:
            cv2.fillPoly(overlay, [port_poly], (30, 30, 30))
            
    main_feed = cv2.addWeighted(overlay, 0.40, frame, 0.60, 0)
    
    # Crisp Edges
    for g_id, poly in zip(glove_ids, glove_polygons):
        is_moving = glove_motion_state.get(g_id, {}).get("is_moving", True)
        
        found_port = None
        for p, g in current_active_gloves.union(current_static_gloves):
            if g == g_id:
                found_port = p
                break
                
        if found_port:
            base_color = PORT_COLORS.get(found_port, (0, 255, 0))
            if is_moving:
                cv2.polylines(main_feed, [poly], True, base_color, 2)
            else:
                dim_color = (int(base_color[0]*0.5), int(base_color[1]*0.5), int(base_color[2]*0.5))
                cv2.polylines(main_feed, [poly], True, dim_color, 2)
                
            M = cv2.moments(poly)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                display_id = found_port.split('_')[-1] if found_port else "?"
                cv2.putText(main_feed, f"G:{display_id}", (cx-15, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)
        else:
            cv2.polylines(main_feed, [poly], True, (255, 255, 255), 1)

    # Render Temporal Persistence (Ghost Polygons) for occluded gloves in grace period
    # This maintains visual continuity and prevents flickering during short tracking failures
    for session_port in active_sessions:
        if session_port not in current_occupied_ports and session_port in port_polygon_history:
            history = port_polygon_history[session_port]
            frames_missed = history["frames_missed"]
            # Keep polygon visible for 20 frames with gradual fade-out
            if frames_missed <= 20: 
                alpha = max(0.2, 0.8 - (frames_missed / 20.0))
                color = history["color"]
                fade_color = (int(color[0]*alpha), int(color[1]*alpha), int(color[2]*alpha))
                cv2.polylines(main_feed, [history["poly"]], True, fade_color, 2)

    for port_name, coords in ports_data.items():
        port_poly = np.array(coords, dtype=np.int32)
        pcx, pcy = port_centroids[port_name]
            
        if port_name in active_ports_only:
            color = PORT_COLORS.get(port_name, (0, 255, 0))
            cv2.polylines(main_feed, [port_poly], True, color, 3)
            cv2.putText(main_feed, f"{port_name} ACTIVE", (pcx - 40, pcy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        elif port_name in static_ports_only:
            base_color = PORT_COLORS.get(port_name, (0, 255, 0))
            dim_color = (int(base_color[0]*0.5), int(base_color[1]*0.5), int(base_color[2]*0.5))
            cv2.polylines(main_feed, [port_poly], True, dim_color, 2)
            cv2.putText(main_feed, f"{port_name} IDLE (STATIC)", (pcx - 50, pcy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, dim_color, 2)
        else:
            cv2.polylines(main_feed, [port_poly], True, (150, 150, 150), 1)
            cv2.putText(main_feed, port_name, (pcx - 20, pcy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    expanded_frame = np.zeros((height, out_width, 3), dtype=np.uint8)
    expanded_frame[:, :width] = main_feed
    cv2.rectangle(expanded_frame, (width, 0), (out_width, height), (25, 20, 20), -1)
    cv2.line(expanded_frame, (width, 0), (width, height), (100, 100, 100), 2)
    
    header_y = 50
    cv2.putText(expanded_frame, "ISOLATOR MONITORING v9", (width + 30, header_y), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(expanded_frame, "CONTIGUOUS PHYSICAL SESSIONS", (width + 30, header_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 200, 255), 1)
    cv2.line(expanded_frame, (width + 30, header_y + 50), (out_width - 30, header_y + 50), (100, 100, 100), 1)
    
    metrics_y = header_y + 80
    cv2.putText(expanded_frame, f"FRAME NO : {frame_count:05d}", (width + 30, metrics_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(expanded_frame, f"TIME     : {timestamp:06.2f} s", (width + 30, metrics_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    status_y = metrics_y + 50
    cv2.putText(expanded_frame, "SYSTEM STATUS:", (width + 30, status_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    if current_active_gloves:
        cv2.putText(expanded_frame, "ACTIVITY DETECTED", (width + 30, status_y + 30), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 0), 2)
        if (frame_count // 10) % 2 == 0:
            cv2.circle(expanded_frame, (out_width - 40, status_y + 20), 8, (0, 255, 0), -1)
    elif static_ports_only:
        cv2.putText(expanded_frame, "SYSTEM IDLE (GLOVE STATIC)", (width + 30, status_y + 30), cv2.FONT_HERSHEY_DUPLEX, 0.6, (150, 200, 255), 2)
        cv2.circle(expanded_frame, (out_width - 40, status_y + 20), 8, (150, 200, 255), -1)
    else:
        cv2.putText(expanded_frame, "SYSTEM IDLE", (width + 30, status_y + 30), cv2.FONT_HERSHEY_DUPLEX, 0.7, (150, 150, 150), 2)
        cv2.circle(expanded_frame, (out_width - 40, status_y + 20), 8, (100, 100, 100), -1)
        
    cv2.line(expanded_frame, (width + 30, status_y + 60), (out_width - 30, status_y + 60), (100, 100, 100), 1)
    
    live_y = status_y + 90
    cv2.putText(expanded_frame, "LIVE INTERVENTIONS:", (width + 30, live_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(expanded_frame, "GLOVE | PORT   | IN TIME | DURATION", (width + 30, live_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
    
    y_offset = live_y + 50
    valid_active_sessions = [s for s in active_sessions.values() if s["total_duration"] >= MIN_SESSION_DURATION_SEC]
    
    if not valid_active_sessions:
        cv2.putText(expanded_frame, "No active interventions", (width + 30, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 100), 1)
        y_offset += 25
    else:
        for session in valid_active_sessions:
            color = PORT_COLORS.get(session["port_name"], (200, 200, 200))
            txt = f"G-{session['glove_id']:<3} | {session['port_name']} (#{session['intervention_num']}) | {session['start_time']:05.1f}s | {session['total_duration']:04.1f}s"
            cv2.putText(expanded_frame, txt, (width + 30, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            y_offset += 25
            
    y_offset += 20
    cv2.line(expanded_frame, (width + 30, y_offset), (out_width - 30, y_offset), (100, 100, 100), 1)
    y_offset += 30
    cv2.putText(expanded_frame, "COMPLETED SESSIONS:", (width + 30, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    y_offset += 25
    cv2.putText(expanded_frame, "GLOVE | PORT   | IN - OUT    | DUR", (width + 30, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
    y_offset += 25
    
    for i, session in enumerate(completed_sessions[:12]): 
        base_color = PORT_COLORS.get(session['port_name'], (200, 200, 200))
        alpha = max(0.3, 1.0 - (i * 0.08))
        f_color = (int(base_color[0]*alpha), int(base_color[1]*alpha), int(base_color[2]*alpha))
        
        txt = f"G-{session['glove_id']:<3} | {session['port_name']} (#{session['intervention_num']}) | {session['start_time']:05.1f}-{session['end_time']:05.1f} | {session['total_duration']:04.1f}s"
        cv2.putText(expanded_frame, txt, (width + 30, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.45, f_color, 1)
        y_offset += 25
    
    writer.write(expanded_frame)
    
    if frame_count % 100 == 0:
        print(f"Processed {frame_count} frames...")
        
    frame_count += 1

writer.release()
cap.release()

# Flush remaining active sessions to CSV
for port_name, session in active_sessions.items():
    if session["total_duration"] >= MIN_SESSION_DURATION_SEC:
        session["end_time"] = session["last_seen"]
        status = "IDLE" if session["idle_duration"] > session["active_duration"] else "ACTIVE"
        csv_f.write(f"COMPLETE,{session['start_time']:.2f},{session['end_time']:.2f},{session['active_duration']:.2f},{session['idle_duration']:.2f},{session['glove_id']},{port_name},{session['intervention_num']},{status}\n")

csv_f.close()

print(f"\nPipeline V9 Complete! Processed from {START_FRAME} to {MAX_FRAMES}.")
print(f"Video saved to: {output_video}")
print(f"Analytics saved to: {csv_log}")
