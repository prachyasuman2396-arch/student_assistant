# Memory Subsystem Migration Notes (Dual-Write → Cutover)

## Phase 1: Schema Creation (Completed — `006_normalized_memory_schema`)
- Added normalized identity (`academic_levels`, `institutions`, `user_profiles`), study artifacts (`flashcards`, `flashcard_reviews`, `quiz_*`), citations (`message_citations`), and 4-tier memory tables (`semantic_memories`, `episodic_events`, `procedural_memories`, `consolidation_jobs`).
- Kept legacy `long_term_memories` and `episodic_memories` tables and JSONB columns intact so no running code breaks.

## Phase 2: Idempotent Backfill (Completed — `007_backfill_normalized_memories`)
- Backfilled existing `long_term_memories` → `semantic_memories` and `episodic_memories` → `episodic_events` using `ON CONFLICT (id) DO NOTHING`.

## Phase 3: Dual-Write Phase (Active — `MEMORY_DUAL_WRITE=true`)
- `MemoryService` writes to both legacy JSONB tables and normalized tables (`NormalizedMemoryUpdater`).
- `MemoryService` / `NormalizedMemoryRetriever` reads from the new normalized tables when a DB session is present.

## Phase 4: Cutover & Rollback
1. Set `MEMORY_DUAL_WRITE=false` once all production reads/writes are verified on normalized tables.
2. Run a final cutover migration (`drop_memory_jsonb_columns`) dropping deprecated `users.full_name`, `users.academic_level`, `messages.citations`, and `long_term_memories` after taking a snapshot backup (`CREATE TABLE _backup_long_term_memories AS SELECT * FROM long_term_memories`).
3. Rollback restores deprecated columns from `_backup_long_term_memories` and re-enables `MEMORY_DUAL_WRITE=true`.
