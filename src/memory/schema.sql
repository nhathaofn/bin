-- bin — 4-tier dual-SQLite WAL memory schema (version 1).
-- Split into two sections loaded separately by src/memory/store.py:
--   1. base_knowledge.db (Semantic + Procedural tiers; portable in .binpkg)
--   2. user_memory.db    (Working + Episodic tiers; private per user/machine)

-- === BASE_KNOWLEDGE_SCHEMA ===

CREATE TABLE IF NOT EXISTS schema_meta (
    version INTEGER PRIMARY KEY,
    db_role TEXT NOT NULL,
    applied_at TEXT NOT NULL,
    concept_vec_dim INTEGER,
    embed_storage_dtype TEXT
);

INSERT OR IGNORE INTO schema_meta (version, db_role, applied_at)
VALUES (1, 'base_knowledge', strftime('%Y-%m-%dT%H:%M:%fZ', 'now'));

-- Tier 2: Semantic Memory

CREATE TABLE IF NOT EXISTS concepts (
    concept_id TEXT PRIMARY KEY,
    onto_type TEXT NOT NULL,
    parent_id TEXT,
    gloss_en TEXT NOT NULL DEFAULT '',
    gloss_vi TEXT NOT NULL DEFAULT '',
    vi_classifier TEXT,
    default_props_json TEXT NOT NULL DEFAULT '[]',
    embed BLOB,
    status TEXT NOT NULL DEFAULT 'SEED' CHECK(status IN ('SEED','CANDIDATE','VERIFIED','REJECTED')),
    created_tick INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_concepts_parent
    ON concepts (parent_id);

CREATE INDEX IF NOT EXISTS idx_concepts_onto_type
    ON concepts (onto_type);

CREATE TABLE IF NOT EXISTS concept_relations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    src_id TEXT NOT NULL,
    rel_type TEXT NOT NULL,
    dst_id TEXT NOT NULL,
    weight REAL NOT NULL DEFAULT 1.0,
    status TEXT NOT NULL DEFAULT 'SEED' CHECK(status IN ('SEED','CANDIDATE','VERIFIED','REJECTED')),
    UNIQUE(src_id, rel_type, dst_id)
);

CREATE INDEX IF NOT EXISTS idx_concept_relations_dst_rel
    ON concept_relations (dst_id, rel_type);

CREATE TABLE IF NOT EXISTS lexicon_en (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    surface TEXT NOT NULL,
    lemma TEXT NOT NULL,
    pos TEXT NOT NULL,
    concept_id TEXT NOT NULL,
    sense_rank INTEGER NOT NULL DEFAULT 1,
    prior_prob REAL NOT NULL DEFAULT 1.0,
    morph_features_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'SEED' CHECK(status IN ('SEED','CANDIDATE','VERIFIED','REJECTED')),
    UNIQUE(surface, pos, concept_id)
);

CREATE INDEX IF NOT EXISTS idx_lexicon_en_lemma
    ON lexicon_en (lemma);

CREATE INDEX IF NOT EXISTS idx_lexicon_en_concept
    ON lexicon_en (concept_id);

CREATE TABLE IF NOT EXISTS lexicon_vi (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    surface TEXT NOT NULL,
    surface_no_accent TEXT NOT NULL,
    pos TEXT NOT NULL,
    concept_id TEXT NOT NULL,
    classifier TEXT,
    sense_rank INTEGER NOT NULL DEFAULT 1,
    prior_prob REAL NOT NULL DEFAULT 1.0,
    is_compound INTEGER NOT NULL DEFAULT 0,
    syllable_count INTEGER NOT NULL DEFAULT 1,
    features_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'SEED' CHECK(status IN ('SEED','CANDIDATE','VERIFIED','REJECTED')),
    UNIQUE(surface, pos, concept_id)
);

CREATE INDEX IF NOT EXISTS idx_lexicon_vi_surface_no_accent
    ON lexicon_vi (surface_no_accent);

CREATE INDEX IF NOT EXISTS idx_lexicon_vi_concept
    ON lexicon_vi (concept_id);

CREATE TABLE IF NOT EXISTS morphology_irregular (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    lang TEXT NOT NULL DEFAULT 'EN',
    lemma TEXT NOT NULL,
    pos TEXT NOT NULL,
    form_tag TEXT NOT NULL,
    inflected TEXT NOT NULL,
    UNIQUE(lang, lemma, pos, form_tag)
);

CREATE INDEX IF NOT EXISTS idx_morphology_irregular_inflected
    ON morphology_irregular (lang, inflected);

CREATE TABLE IF NOT EXISTS semantic_facts (
    fact_id INTEGER PRIMARY KEY AUTOINCREMENT,
    src_id TEXT NOT NULL,
    rel_type TEXT NOT NULL,
    dst_id TEXT NOT NULL,
    fact_kind TEXT NOT NULL CHECK(fact_kind IN ('TRANSIENT','DEFINITIONAL')),
    polarity INTEGER NOT NULL DEFAULT 1 CHECK(polarity IN (-1, 1)),
    confidence REAL NOT NULL DEFAULT 1.0,
    valid_from_tick INTEGER NOT NULL DEFAULT 0,
    valid_to_tick INTEGER,
    conflict_flag INTEGER NOT NULL DEFAULT 0,
    conflict_group TEXT,
    source TEXT NOT NULL DEFAULT 'seed',
    status TEXT NOT NULL DEFAULT 'VERIFIED' CHECK(status IN ('SEED','CANDIDATE','VERIFIED','REJECTED')),
    embed BLOB,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    CHECK(valid_to_tick IS NULL OR valid_to_tick >= valid_from_tick)
);

CREATE INDEX IF NOT EXISTS idx_semantic_facts_src_rel_valid
    ON semantic_facts (src_id, rel_type, valid_to_tick);

CREATE INDEX IF NOT EXISTS idx_semantic_facts_dst_rel_valid
    ON semantic_facts (dst_id, rel_type, valid_to_tick);

CREATE INDEX IF NOT EXISTS idx_semantic_facts_src_valid
    ON semantic_facts (src_id, valid_to_tick);

CREATE INDEX IF NOT EXISTS idx_semantic_facts_dst_valid
    ON semantic_facts (dst_id, valid_to_tick);

CREATE INDEX IF NOT EXISTS idx_semantic_facts_valid_to
    ON semantic_facts (valid_to_tick);

CREATE INDEX IF NOT EXISTS idx_semantic_facts_active_conflicts
    ON semantic_facts (conflict_group)
    WHERE conflict_flag = 1 AND valid_to_tick IS NULL;

CREATE INDEX IF NOT EXISTS idx_semantic_facts_source
    ON semantic_facts (source);

-- Tier 4: Procedural Memory

CREATE TABLE IF NOT EXISTS constructions (
    construction_id TEXT PRIMARY KEY,
    lang TEXT NOT NULL CHECK(lang IN ('EN','VI')),
    intent TEXT NOT NULL,
    name TEXT NOT NULL,
    pattern_json TEXT NOT NULL,
    frame_template_json TEXT NOT NULL,
    priority REAL NOT NULL DEFAULT 1.0,
    status TEXT NOT NULL DEFAULT 'SEED' CHECK(status IN ('SEED','CANDIDATE','VERIFIED','REJECTED')),
    mdl_gain REAL NOT NULL DEFAULT 0.0,
    usage_count INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_constructions_lang_intent_status
    ON constructions (lang, intent, status);

CREATE TABLE IF NOT EXISTS pragmatic_wrappers (
    wrapper_id TEXT PRIMARY KEY,
    lang TEXT NOT NULL CHECK(lang IN ('EN','VI')),
    position TEXT NOT NULL CHECK(position IN ('PREFIX','SUFFIX','CIRCUMFIX')),
    prefix_text TEXT NOT NULL DEFAULT '',
    suffix_text TEXT NOT NULL DEFAULT '',
    nuance_tag TEXT NOT NULL,
    nuance_vec_ref INTEGER NOT NULL DEFAULT 0,
    allowed_intents_json TEXT NOT NULL DEFAULT '[]',
    priority REAL NOT NULL DEFAULT 1.0,
    status TEXT NOT NULL DEFAULT 'SEED' CHECK(status IN ('SEED','CANDIDATE','VERIFIED','REJECTED'))
);

CREATE INDEX IF NOT EXISTS idx_pragmatic_wrappers_lang_pos_status
    ON pragmatic_wrappers (lang, position, status);

CREATE TABLE IF NOT EXISTS collocations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    lang TEXT NOT NULL CHECK(lang IN ('EN','VI')),
    head_id TEXT NOT NULL,
    dep_id TEXT NOT NULL,
    rel_type TEXT NOT NULL DEFAULT 'COLLOC',
    surface_hint TEXT NOT NULL DEFAULT '',
    score REAL NOT NULL DEFAULT 1.0,
    status TEXT NOT NULL DEFAULT 'SEED' CHECK(status IN ('SEED','CANDIDATE','VERIFIED','REJECTED')),
    UNIQUE(lang, head_id, dep_id, rel_type)
);

CREATE INDEX IF NOT EXISTS idx_collocations_dep
    ON collocations (dep_id);

CREATE TABLE IF NOT EXISTS induction_candidates (
    candidate_id INTEGER PRIMARY KEY AUTOINCREMENT,
    lang TEXT NOT NULL CHECK(lang IN ('EN','VI')),
    intent TEXT NOT NULL,
    pattern_json TEXT NOT NULL,
    frame_template_json TEXT NOT NULL DEFAULT '{}',
    match_count INTEGER NOT NULL DEFAULT 0,
    conflicts INTEGER NOT NULL DEFAULT 0,
    mdl_gain REAL NOT NULL DEFAULT 0.0,
    roundtrip_acc REAL,
    roundtrip_samples INTEGER NOT NULL DEFAULT 0,
    sample_sentences_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'CANDIDATE' CHECK(status IN ('SEED','CANDIDATE','VERIFIED','REJECTED')),
    promoted_construction_id TEXT,
    created_tick INTEGER NOT NULL DEFAULT 0,
    updated_tick INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_induction_candidates_status_lang
    ON induction_candidates (status, lang);

-- === USER_MEMORY_SCHEMA ===

CREATE TABLE IF NOT EXISTS schema_meta (
    version INTEGER PRIMARY KEY,
    db_role TEXT NOT NULL,
    applied_at TEXT NOT NULL,
    concept_vec_dim INTEGER,
    embed_storage_dtype TEXT
);

INSERT OR IGNORE INTO schema_meta (version, db_role, applied_at)
VALUES (1, 'user_memory', strftime('%Y-%m-%dT%H:%M:%fZ', 'now'));

-- Tier 1: Working Memory

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    current_tick INTEGER NOT NULL DEFAULT 0,
    active_lang TEXT NOT NULL DEFAULT 'EN' CHECK(active_lang IN ('EN','VI')),
    state_blob BLOB,
    state_dtype TEXT NOT NULL DEFAULT 'bfloat16',
    coref_table_json TEXT NOT NULL DEFAULT '{}',
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS working_turns (
    turn_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('user','assistant','system')),
    lang TEXT NOT NULL CHECK(lang IN ('EN','VI')),
    raw_text TEXT NOT NULL,
    turn_graph_json TEXT NOT NULL DEFAULT '{}',
    coref_map_json TEXT NOT NULL DEFAULT '{}',
    tick INTEGER NOT NULL DEFAULT 0,
    UNIQUE(session_id, turn_index)
);

-- Tier 3: Episodic Memory

CREATE TABLE IF NOT EXISTS episodes (
    episode_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT,
    tick INTEGER NOT NULL DEFAULT 0,
    lang TEXT NOT NULL CHECK(lang IN ('EN','VI')),
    input_text TEXT NOT NULL,
    output_text TEXT NOT NULL DEFAULT '',
    reward REAL,
    trace_json TEXT NOT NULL DEFAULT '{}',
    embed BLOB,
    archived INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_episodes_session_tick
    ON episodes (session_id, tick DESC);

CREATE INDEX IF NOT EXISTS idx_episodes_archived_tick
    ON episodes (archived, tick DESC);

CREATE INDEX IF NOT EXISTS idx_episodes_archived_session_tick
    ON episodes (archived, session_id, tick DESC, episode_id DESC);

CREATE TABLE IF NOT EXISTS corrections (
    correction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT,
    episode_id INTEGER,
    lang TEXT NOT NULL CHECK(lang IN ('EN','VI')),
    bad_text TEXT NOT NULL,
    fixed_text TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    tick INTEGER NOT NULL DEFAULT 0,
    applied INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_corrections_applied_lang
    ON corrections (applied, lang);

CREATE TABLE IF NOT EXISTS replay_buffer (
    item_id INTEGER PRIMARY KEY AUTOINCREMENT,
    episode_id INTEGER,
    bucket TEXT NOT NULL DEFAULT 'new' CHECK(bucket IN ('new','correction','mini_world','review')),
    level INTEGER NOT NULL DEFAULT 0,
    payload_json TEXT NOT NULL,
    surprise_score REAL NOT NULL DEFAULT 0.0,
    teacher_logits BLOB,
    teacher_logits_shape TEXT NOT NULL DEFAULT '',
    teacher_logits_dtype TEXT NOT NULL DEFAULT 'float16',
    priority REAL NOT NULL DEFAULT 1.0,
    archived INTEGER NOT NULL DEFAULT 0,
    created_tick INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_replay_buffer_archived_bucket_priority
    ON replay_buffer (archived, bucket, priority DESC, item_id DESC);

CREATE INDEX IF NOT EXISTS idx_replay_buffer_archived_level_priority
    ON replay_buffer (archived, level, priority DESC, item_id DESC);
