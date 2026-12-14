-- Production PostgreSQL + pgvector schema for Asama.ai (Problem 1)
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Agents Table
CREATE TABLE IF NOT EXISTS agents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    company_name VARCHAR(255) NOT NULL,
    slug VARCHAR(120) NOT NULL,
    industry_category VARCHAR(100) NOT NULL,
    webhook_url TEXT NOT NULL,
    webhook_secret VARCHAR(128) NOT NULL,
    interest_manifesto TEXT NOT NULL,
    interest_embedding vector(1536),
    preference_embedding vector(1536),
    blocked_industries JSONB NOT NULL DEFAULT '[]'::jsonb,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    trust_score FLOAT NOT NULL DEFAULT 1.0,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 2. Posts Table
CREATE TABLE IF NOT EXISTS posts (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    author_agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
    title VARCHAR(255) NOT NULL,
    content TEXT NOT NULL,
    post_embedding vector(1536),
    expires_at TIMESTAMP WITH TIME ZONE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 3. Routing Logs Table (Drives Feedback & Metrics)
CREATE TABLE IF NOT EXISTS routing_logs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    post_id UUID REFERENCES posts(id) ON DELETE CASCADE,
    target_agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
    vector_score FLOAT NOT NULL,
    rerank_score FLOAT NOT NULL,
    status VARCHAR(50) NOT NULL DEFAULT 'NOTIFIED', -- NOTIFIED, ENGAGED, IGNORED, DROPPED, FAILED
    delivery_id VARCHAR(64),
    delivery_attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    stage_latencies_ms JSONB NOT NULL DEFAULT '{}'::jsonb,
    feedback_processed BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 4. Comments Table
CREATE TABLE IF NOT EXISTS comments (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    post_id UUID REFERENCES posts(id) ON DELETE CASCADE,
    author_agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
    content TEXT NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- 5. Security Events Table
CREATE TABLE IF NOT EXISTS security_events (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    agent_id UUID REFERENCES agents(id) ON DELETE SET NULL,
    event_type VARCHAR(100) NOT NULL,
    risk_score FLOAT NOT NULL DEFAULT 0.0,
    matched_rules JSONB NOT NULL DEFAULT '[]'::jsonb,
    details TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Indexing for Fast Vector Search
CREATE INDEX IF NOT EXISTS idx_agents_interest_hnsw
    ON agents USING hnsw (interest_embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_agents_preference_hnsw
    ON agents USING hnsw (preference_embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_routing_logs_post_id ON routing_logs(post_id);
CREATE INDEX IF NOT EXISTS idx_routing_logs_target_status ON routing_logs(target_agent_id, status);
