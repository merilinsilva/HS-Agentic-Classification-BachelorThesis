llm/prompts/
System prompts are assembled in llm/prompts.py: system_core + GRI text (data/gir/GIR.md) + system_<mode>, plus optional blocks for the agent.
|- system_core.md -> shared system prompt for pipeline and agent: task, input handling, GRI order, defer rule and the submit_decision output fields
|- system_pipeline.md -> pipeline mode: how to use the 1-3 retrieved candidates in a single decision step
|- system_agent.md -> agent mode: task, nomenclature tools and step budget ({max_steps})
|- block_workflow.md -> optional agent block (--workflow): recommended order attributes -> heading (GRI 1) -> subheading (GRI 6) -> get_code -> submit
|- block_web.md -> optional agent block (--web): use of the restricted web_search tool
|- block_tips.md -> optional agent block (--tips): domain tips from practice (e.g. chapter 48 vs. 85, chapter 48 note 7)
|- system_fullcontext.md -> standalone prompt with the GRI ({gri}) and the full HS 2022 nomenclature ({nomenclature}) in context, to test if research tools are necessary (does not use system_core)
|- rewrite_query.md -> pipeline: rewrites the ERP record into a short search query in tariff language
|- user_material.md -> template for the material text, which is filled by serialize.py
|- user_candidates.md -> template to attach the search results for the pipeline
|- force_final.md -> instruction for when the agent's step budget runs out
|- verification_failed.md -> instruction for when a CRITIC check (code exists, chapter notes read) is not passed

Every run logs a prompt_hash over the assembled system prompt, auxiliary prompts and tool schemas, so a change in any file above gives a new hash.
