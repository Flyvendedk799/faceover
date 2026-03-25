# FaceVoice Agentic Architecture Plan

## Vision
Transform FaceVoice from a reactive tool-calling system into a truly intelligent multi-agent architecture where specialized agents collaborate, learn from experience, and proactively anticipate user needs.

---

## Pattern 1: Multi-Agent Orchestration

Replace the monolithic voice pipeline with a **supervisor agent** that delegates to specialized sub-agents:

### Agent Roles
- **Vision Agent** — Owns camera perception. Fuses YOLO detections with GPT-4o Vision identifications. Maintains a scene graph (what's where, what moved, what changed). Resolves conflicts between YOLO labels and Vision API results autonomously.
- **Memory Agent** — Owns all persistence. Decides what to remember, what to forget. Runs fact extraction. Retrieves relevant memories before the conversation agent responds. Pre-fetches context for known faces.
- **Conversation Agent** — Owns the voice interaction. Receives enriched context from Vision and Memory agents. Decides when to speak, what to say, whether to ask a clarifying question.
- **Supervisor** — Routes incoming events (new face, speech detected, object identified) to the right agent. Resolves conflicts between agents. Maintains global state.

### Implementation
Create `core/agents/` module:
- `supervisor.py` — Event router + conflict resolver
- `vision_agent.py` — Scene graph maintenance, YOLO+Vision fusion
- `memory_agent.py` — Autonomous memory management
- `conversation_agent.py` — Response planning

---

## Pattern 2: Reflection (Self-Correction Loop)

The Vision Agent should evaluate its own outputs and self-correct:

### Object Identification Reflection Loop
```
1. YOLO detects "cell phone" (confidence 0.57)
2. Vision Agent evaluates: "Is 'cell phone' likely here? User was showing a drink."
3. If uncertain, trigger GPT-4o Vision for verification
4. Compare result with YOLO → learn the correction
5. Apply correction to tracker + store in DB for future
```

### Face Recognition Reflection
```
1. Matcher returns "Tobias" (score 0.47)
2. Reflection: "Score is borderline. Previously Tobias scored 0.7+."
3. Decision: Accept but flag as low-confidence, request re-verification on next detection
```

### Implementation
Add `_reflect_on_detection()` to the pipeline that checks YOLO output plausibility against recent scene context and stored object history.

---

## Pattern 3: Learning and Adaptation

The system should get smarter with every interaction:

### Correction Learning
When the user says "that's not a cell phone, it's a Pepsi can":
1. Store the correction: `{yolo_class: "cell phone", actual: "Pepsi can", bbox_region: "bottom-left", context: "user holding"}`
2. Next time YOLO says "cell phone" in a similar context (hand region, similar size), auto-correct to "Pepsi can"
3. Build a **correction history** in the DB — a learned mapping from (yolo_class, context) → correct_label

### Confidence Calibration
Track YOLO accuracy per class over time:
- "bottle" → 80% correct (trust it)
- "cell phone" → 40% correct (auto-verify with Vision API)
- "cup" → 60% correct (verify when user is holding something)

### Implementation
- Add `corrections` table: yolo_label, actual_label, context, bbox_region, timestamp
- Add `class_accuracy` table: yolo_label, correct_count, total_count
- Vision Agent auto-triggers GPT-4o Vision for low-accuracy classes

---

## Pattern 4: Routing (Intelligent Event Dispatch)

Not all events need the same handling. Route based on confidence and context:

### Detection Routing
```
YOLO detection arrives:
  ├─ confidence > 0.8 AND known class accuracy > 70% → TRUST (show immediately)
  ├─ confidence > 0.6 AND known override exists → APPLY OVERRIDE (show with custom label)
  ├─ confidence > 0.5 AND class accuracy < 50% → VERIFY (queue GPT-4o Vision check)
  └─ confidence < 0.5 → IGNORE (noise)
```

### Voice Event Routing
```
User speech detected:
  ├─ Contains object reference ("what is this?") → Route to Vision Agent
  ├─ Contains name ("call me X") → Route to Memory Agent
  ├─ Contains question about past ("when did you last see X?") → Route to Memory Agent
  └─ General conversation → Route to Conversation Agent
```

---

## Pattern 5: Parallelization

Run independent analyses concurrently:

### Current (Sequential)
```
Frame → Face Detection (50ms) → YOLO (30ms) → Motion (5ms) → Display
Total: 85ms per detection frame
```

### Proposed (Parallel)
```
Frame → ┬─ Face Detection (50ms)  ─┐
        ├─ YOLO (30ms)             ├─ Merge → Display
        └─ Motion (5ms)           ─┘
Total: 50ms per detection frame (limited by slowest)
```

### Implementation
Use Python `concurrent.futures.ThreadPoolExecutor` to run detection, YOLO, and motion in parallel on detection frames.

---

## Pattern 6: Exploration and Discovery

The AI should proactively seek information, not just respond:

### Proactive Object Discovery
- When a new object appears that YOLO can't confidently classify, automatically queue a GPT-4o Vision check (don't wait for the user to ask)
- When the user picks up a new object, detect the motion + new bbox and pre-emptively identify it

### Context-Aware Anticipation
- If the user asked about "what's on my desk?" 5 minutes ago, and a new object appears on the desk, proactively mention it
- If the user is in a meeting (multiple faces), reduce proactive announcements to avoid interrupting

---

## Pattern 7: Memory Management (Hierarchical)

### Three-Tier Memory
1. **Working Memory** (in-process) — Current scene graph, active conversation context, recent tool results. Ephemeral, resets on restart.
2. **Session Memory** (SQLite) — Conversation turns, identified objects, face sightings this session. Persists within session.
3. **Long-Term Memory** (Embeddings + DB) — Facts about people, object preferences, learned corrections, relationship graph. Persists forever.

### Memory-Driven Context Engineering
Before the AI responds, the Memory Agent assembles a rich context:
```
[Current Scene] Tobias (engaged, center) holding Pepsi can
[Working Memory] Just asked about the Pepsi can 30s ago
[Session Memory] Tobias mentioned he's thirsty
[Long-Term Memory] Tobias drinks Pepsi regularly (seen 5x)
[Corrections] "cell phone" in hand-region → usually "Pepsi can" for Tobias
```

---

## Pattern 8: Goal Setting and Monitoring

Give the system explicit goals to track:

### Scene Understanding Goals
- "Identify all objects visible within 5 seconds of appearance"
- "Maintain face track for known people without fragmentation"
- "Keep YOLO label accuracy above 80% through auto-correction"

### Conversation Goals
- "Respond within 3 seconds of user speech ending"
- "Use visual feedback (label overrides, toasts) for every object identification"
- "Remember at least 1 new fact per conversation session"

### Implementation
Add a `GoalTracker` that monitors metrics and triggers corrective actions when goals are missed.

---

## Implementation Priority

### Phase A (Immediate — fix current bugs)
1. Fix YOLO→Vision label propagation completely
2. Add correction learning DB table
3. Auto-trigger Vision API for low-confidence YOLO detections

### Phase B (Short-term — intelligent routing)
4. Implement confidence-based detection routing
5. Parallel face+YOLO+motion detection
6. Proactive object discovery

### Phase C (Medium-term — multi-agent)
7. Refactor into Vision/Memory/Conversation agents
8. Hierarchical memory with context engineering
9. Reflection loops for self-correction

### Phase D (Long-term — full autonomy)
10. Goal tracking and monitoring
11. Correction learning and confidence calibration
12. Exploration and discovery behaviors
