from pydantic import BaseModel
from agents import (
    Agent, Runner,
    GuardrailFunctionOutput,
    input_guardrail, output_guardrail,
    InputGuardrailTripwireTriggered, OutputGuardrailTripwireTriggered,
    handoff
)

# Guardrail model
class SafeOutput(BaseModel):
    is_safe: bool
    message: str

# Guardrail agent
guardrail_agent = Agent(
    name="Safety Guardrail",
    instructions="Detect any unsafe or disallowed operations.",
    output_type=SafeOutput
)

# Guardrail decorators
@input_guardrail
async def safety_input_guardrail(ctx, agent, user_input):
    result = await Runner.run(guardrail_agent, user_input, context=ctx.context)
    output: SafeOutput = result.final_output
    return GuardrailFunctionOutput(output_info=output, tripwire_triggered=not output.is_safe)

@output_guardrail
async def safety_output_guardrail(ctx, agent, output_obj: SafeOutput):
    result = await Runner.run(guardrail_agent, output_obj.message, context=ctx.context)
    output: SafeOutput = result.final_output
    return GuardrailFunctionOutput(output_info=output, tripwire_triggered=not output.is_safe)

# Define OpenAI agent
openai_agent = Agent(
    name="OpenAI Agent",
    instructions="Handle general AI or fallback tasks."
)

# Define Bank agent
bank_agent = Agent(
    name="Bank Agent",
    instructions="Securely handle banking-related operations — e.g., account info, transactions."
)

# Define Customer Service Agent (optional)
customer_agent = Agent(
    name="Customer Service Agent",
    instructions="Answer non-banking and non-technical inquiries."
)

# Triage agent to route to appropriate agent
triage_agent = Agent(
    name="Triage Agent",
    instructions=(
        "Route the request. If it's banking-related, use Bank Agent; "
        "else if it's general AI, use OpenAI Agent; otherwise use Customer Service."
    ),
    handoffs=[bank_agent, openai_agent, customer_agent],
    input_guardrails=[safety_input_guardrail],
    output_guardrails=[safety_output_guardrail]
)

# Runner function
async def run_triage(user_message: str):
    try:
        res = await Runner.run(triage_agent, user_message)
        print(res.final_output)
    except InputGuardrailTripwireTriggered:
        print("Input blocked: unsafe content detected.")
    except OutputGuardrailTripwireTriggered:
        print("Output blocked: unsafe content detected.")

# Example usage:
if __name__ == "__main__":
    import asyncio
    asyncio.run(run_triage("I'd like to check my bank account balance."))
