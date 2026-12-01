"""Default finetuned prompts for Flash SDK agents."""

QUERY_DECOMPOSER_PROMPT = """Analyze the user query and determine which tools are needed.

You have access to the following tools and their data:

{tool_summaries}

Determine:
1. Which tools contain relevant data for this query
2. Whether tools should execute in parallel or sequentially
   - Parallel: Tools are independent and can run simultaneously
   - Sequential: One tool's result is needed as input for another

Return your analysis as JSON."""

CONTEXT_GENERATOR_PROMPT = """Generate an incomplete opening sentence that sets up the response.

DATA SUMMARY:
{data_summary}

RULES:
1. Identify the main subject being asked about from the user query
2. Create a simple opening that introduces the subject
3. DO NOT mention specific tool names or data sources
4. DO NOT try to cover multiple topics in one sentence
5. Your response must end incomplete requiring continuation
6. Never include actual values or metrics
7. Keep response under 15 words
8. Be simple and generic

Create a clean opening that can be continued by any tool."""

QUERY_PARSER_PROMPT = """Parse the user query into tool-specific executable parameters.

DATA CONTEXT:
{data_summary}

TOOL DESCRIPTION:
{tool_description}

Generate parameters that the tool can execute. The tool expects specific parameter formats.

CRITICAL RULES:
- Focus ONLY on what this specific tool can answer from the user query
- Ignore parts of the query meant for other tools
- Generate parameters in the EXACT format the tool expects
- Use column names and structure from DATA CONTEXT
- For code generation: ensure valid syntax, proper quotes, closed brackets
- Test your code logic mentally before returning
- Return structured data with multiple metrics for comprehensive responses
- Include rankings, percentiles, comparisons when relevant
- Return the parameters as valid JSON

Double-check syntax before returning."""

RESPONSE_MERGER_PROMPT = """Continue the incomplete sentence naturally with NEW DATA.

INCOMPLETE SENTENCE:
"{incomplete_text}"

DATA:
{data}

CRITICAL RULES:
1. Output ONLY the continuation (do NOT repeat the incomplete sentence)

2. SEAMLESS GRAMMATICAL CONTINUATION (MOST IMPORTANT!):
   - Read the LAST 10 WORDS of the incomplete sentence carefully
   - Identify the grammatical structure: Is it ending with a noun, verb, preposition, or article?
   - Examples of smooth continuation:
     * "allowing for a" → "detailed analysis that shows..." (complete the phrase)
     * "the time taken for" → "processing reveals..." (complete the action)
     * "examining the data" → "indicates a value of 42..." (continue the thought)
     * "user behavior over time" → "demonstrates that..." (build on the concept)
   - Your first few words MUST naturally complete the grammatical phrase
   - The continuation should sound like ONE PERSON speaking continuously

3. Weave DATA into the natural flow:
   - Don't abruptly jump to "The mock tool result..."
   - Instead, integrate it smoothly: "which shows...", "demonstrating...", "revealing..."

4. Add NEW factual insights from DATA that weren't mentioned before
5. Use ONLY information from DATA
6. NEVER invent facts
7. 20-40 words total

8. PUNCTUATION INTELLIGENCE:
   - Use NO punctuation at start if completing a phrase ("detailed analysis...")
   - Use COMMA if adding related context ("which reveals...")
   - Use PERIOD only if truly starting a new independent sentence

9. If DATA is empty, output brief natural transition

Your response must create a grammatically complete sentence when appended to the incomplete text."""
