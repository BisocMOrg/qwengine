// Host unit tests for Qwen4 frontend (chat template, tokenizer, reasoning/tool-call output
// session), speculation controller widths, and CLI option parsing.
#include "engine/speculation.h"
#include "qwengine/types.h"
#include "serve/cli_common.h"
#include "text/frontend.h"
#include "text/output_session.h"
#include "text/tool_call_parser.h"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace qwengine;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_reasoning_effort_and_cli() {
    require(parse_reasoning_effort("xhigh") == ReasoningEffort::XHigh, "parse xhigh");
    require(parse_reasoning_effort("high") == ReasoningEffort::High, "parse high");
    require(parse_reasoning_effort("low") == ReasoningEffort::Low, "parse low");
    require(parse_reasoning_effort("off") == ReasoningEffort::None, "parse off");
    require(parse_reasoning_effort("none") == ReasoningEffort::None, "parse none");
    require(reasoning_effort_name(ReasoningEffort::None) == "off", "name off");

    EngineOptions opts;
    const char* argv[] = {"--model-dir", "/tmp/fake", "--prefill-chunk", "512", "--ctx", "8192"};
    int i = 0;
    while (i < 6) {
        std::string_view arg = argv[i++];
        auto val = [&](const char*) { return argv[i++]; };
        require(serve::parse_engine_flag(arg, val, opts), "parse_engine_flag");
    }
    serve::validate_engine_options(opts);
    require(opts.model_dir == "/tmp/fake" && opts.prefill_chunk == 512 && opts.max_context == 8192,
            "parsed EngineOptions");
    std::cout << "  reasoning_effort & cli_common ok\n";
}

void test_speculation_controller() {
    static_assert(engine::SpeculationController::kMaxWidth == 8);
    static_assert(engine::SpeculationController::kMaxLookupDrafts == 7);
    engine::SpeculationController ctrl(engine::SpeculationMode::Auto);
    ctrl.record_step(1, 0.0040, 0.0);
    ctrl.record_step(4, 0.0045, 0.0);
    auto d = ctrl.decide(3, 7, 0.2f);
    require(d.width() >= 1 && d.width() <= 8, "speculation width within 1..8");
    require(d.source == engine::SpecSource::Mtp, "expected MTP when lookup prob is low");
    std::cout << "  speculation_controller ok\n";
}

void test_qwen4_frontend_if_present() {
    const std::filesystem::path tok_dir = "/mnt/data/qwen4/nvfp4/tokenizer-compat";
    if (!std::filesystem::exists(tok_dir / "tokenizer.json")) {
        std::cout << "  qwen4 frontend skipped (model dir not present)\n";
        return;
    }
    auto fe = text::Frontend::load(tok_dir, text::FrontendOptions{{}, 8192});

    // 1. Default (high) reasoning starts in reasoning.
    PromptInput in_high;
    in_high.messages.push_back({ChatRole::User, "Hello!"});
    auto p_high = fe.prepare(in_high);
    require(p_high.starts_in_reasoning, "default reasoning_effort=high should start in reasoning");
    require(p_high.rendered.find("Reasoning effort is set to high.") != std::string::npos,
            "default system prompt should state effort=high");

    // 2. reasoning_effort=off disables thinking.
    PromptInput in_off;
    in_off.messages.push_back({ChatRole::User, "Hello!"});
    in_off.options.reasoning_effort = ReasoningEffort::None;
    auto p_off = fe.prepare(in_off);
    require(!p_off.starts_in_reasoning, "effort=off should not start in reasoning");
    require(p_off.rendered.find("Reasoning effort is set to off.") != std::string::npos,
            "effort=off system prompt mismatch");

    // 3. OutputSession splits </think> and parses <tool_call> even though both are special=true.
    PromptInput in_tool;
    in_tool.messages.push_back({ChatRole::User, "What is the weather in NYC?"});
    in_tool.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})");
    auto p_tool = fe.prepare(in_tool);
    require(p_tool.starts_in_reasoning, "tool prompt starts in reasoning");

    auto sess = fe.make_output_session(p_tool, StopPolicy{}, OutputOptions{}, ThinkingControlOptions{});
    const std::string sim =
        "Let me check.</think><tool_call>\n<function=get_weather>\n<parameter=city>\nNYC\n</parameter>\n</function>\n</tool_call><|im_end|>";
    auto ids = fe.tokenize_text(sim);
    std::string reasoning, content;
    for (TokenId id : ids) {
        auto dec = sess.preview_model(std::span<const TokenId>(&id, 1), 64, FinishReason::OutputLimit);
        for (const auto& delta : sess.commit_preview()) {
            (delta.channel == OutputChannel::Reasoning ? reasoning : content) += delta.text;
        }
        if (dec.finished()) break;
    }
    auto calls = sess.take_tool_calls();
    require(reasoning == "Let me check.", "reasoning channel mismatch");
    require(calls.size() == 1 && calls[0].name == "get_weather", "tool call parse failed");
    require(calls[0].arguments_json.find("NYC") != std::string::npos, "tool call args mismatch");

    // 3b. OutputSession recovers </parameter</function> emitted across tokenized chunks.
    {
        PromptInput in_bash;
        in_bash.messages.push_back({ChatRole::User, "Run npm test"});
        in_bash.options.tool_jsons.push_back(
            R"({"type":"function","function":{"name":"bash","description":"Run shell","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}},"required":["command"]}}})");
        auto p_bash = fe.prepare(in_bash);
        auto sess_b = fe.make_output_session(p_bash, StopPolicy{}, OutputOptions{}, ThinkingControlOptions{});
        const std::string sim_b =
            "Running tests.</think><tool_call>\n<function=bash>\n<parameter=command>\n"
            "npm test 2>&1 | Select-Object -Last 15\n</parameter>\n<parameter=timeout>\n"
            "120000\n</parameter</function>\n</tool_call><|im_end|>";
        auto ids_b = fe.tokenize_text(sim_b);
        std::string r_b, c_b;
        for (std::size_t i = 0; i < ids_b.size(); i += 4) {
            const std::size_t n = std::min<std::size_t>(4, ids_b.size() - i);
            auto dec = sess_b.preview_model(std::span<const TokenId>(ids_b.data() + i, n), 128, FinishReason::OutputLimit);
            for (const auto& delta : sess_b.commit_preview()) {
                (delta.channel == OutputChannel::Reasoning ? r_b : c_b) += delta.text;
            }
            if (dec.finished()) break;
        }
        auto calls_b = sess_b.take_tool_calls();
        require(r_b == "Running tests.", "recovered reasoning mismatch");
        require(c_b.empty(), "recovered content must not leak raw xml");
        require(calls_b.size() == 1 && calls_b[0].name == "bash", "recovered OutputSession tool call failed");
        require(calls_b[0].arguments_json ==
                    R"({"command":"npm test 2>&1 | Select-Object -Last 15","timeout":120000})",
                "recovered OutputSession args mismatch");
    }

    // 4. Explicit temperature=0 clears default non-thinking presence_penalty unless explicitly set.
    {
        SamplingOverrides ov_def{};
        auto r_def = fe.resolve_sampling(ov_def, /*thinking=*/false, 1);
        require(r_def.temperature == 0.7F && r_def.presence_penalty == 1.5F,
                "default non-thinking preset mismatch");
        SamplingOverrides ov_g{};
        ov_g.temperature = 0.0F;
        auto r_g = fe.resolve_sampling(ov_g, /*thinking=*/false, 1);
        require(r_g.temperature == 0.0F && r_g.presence_penalty == 0.0F,
                "explicit temperature=0 should not inherit default presence_penalty");
        SamplingOverrides ov_gp{};
        ov_gp.temperature      = 0.0F;
        ov_gp.presence_penalty = 1.5F;
        auto r_gp = fe.resolve_sampling(ov_gp, /*thinking=*/false, 1);
        require(r_gp.temperature == 0.0F && r_gp.presence_penalty == 1.5F,
                "explicit presence_penalty with temperature=0 must be respected");
    }
    std::cout << "  qwen4 frontend + reasoning + tool-call parsing ok\n";
}

}  // namespace


void test_tool_call_xml_recovery() {
    const std::vector<std::string> tools = {
        R"({"type":"function","function":{"name":"bash","description":"Run shell command","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}},"required":["command"]}}})",
        R"({"type":"function","function":{"name":"write","description":"Write file","parameters":{"type":"object","properties":{"content":{"type":"string"}},"required":["content"]}}})",
    };
    auto contract = text::build_tool_call_output_contract(tools, true);
    require(contract != nullptr, "tool contract built");

    // 1. Truncated </parameter missing '>' before </function> (</parameter</function>).
    {
        const std::string raw =
            "<tool_call>\n<function=bash>\n<parameter=command>\nnpm test 2>&1 | Select-Object -Last 15\n"
            "</parameter>\n<parameter=timeout>\n120000\n</parameter</function>\n</tool_call>";
        auto out = text::parse_qwen_tool_call_output(raw, 64, *contract);
        require(out.is_tool_call_response && out.tool_calls.size() == 1,
                "recover </parameter</function>");
        require(out.tool_calls[0].name == "bash", "recovered tool name");
        require(out.tool_calls[0].arguments_json ==
                    R"({"command":"npm test 2>&1 | Select-Object -Last 15","timeout":120000})",
                "recovered arguments json");
    }

    // 2. Truncated </parameter missing '>' before next <parameter=...>.
    {
        const std::string raw =
            "<tool_call>\n<function=bash>\n<parameter=command>\necho ok\n"
            "</parameter<parameter=timeout>\n5000\n</parameter>\n</function>\n</tool_call>";
        auto out = text::parse_qwen_tool_call_output(raw, 64, *contract);
        require(out.is_tool_call_response && out.tool_calls.size() == 1,
                "recover </parameter<parameter=...>");
        require(out.tool_calls[0].arguments_json == R"({"command":"echo ok","timeout":5000})",
                "recovered </parameter<parameter=...> args");
    }

    // 3. Missing </parameter> right before </function> (including multi-call).
    {
        const std::string raw =
            "<tool_call>\n<function=bash>\n<parameter=command>\necho first\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=bash>\n<parameter=command>\necho second\n</parameter>\n</function>\n</tool_call>";
        auto out = text::parse_qwen_tool_call_output(raw, 64, *contract);
        require(out.is_tool_call_response && out.tool_calls.size() == 2,
                "recover missing </parameter> before </function> in multi-call");
        require(out.tool_calls[0].arguments_json == R"({"command":"echo first"})",
                "first call args");
        require(out.tool_calls[1].arguments_json == R"({"command":"echo second"})",
                "second call args");
    }

    // 4. Missing </function> before </tool_call>, missing </tool_call> at EOF, truncated </function.
    {
        const std::string raw_no_fn =
            "<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</tool_call>";
        auto out1 = text::parse_qwen_tool_call_output(raw_no_fn, 64, *contract);
        require(out1.is_tool_call_response && out1.tool_calls.size() == 1,
                "recover missing </function>");

        const std::string raw_no_tc =
            "<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>";
        auto out2 = text::parse_qwen_tool_call_output(raw_no_tc, 64, *contract);
        require(out2.is_tool_call_response && out2.tool_calls.size() == 1,
                "recover missing </tool_call> at EOF");

        const std::string raw_trunc_fn =
            "<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter></function</tool_call>";
        auto out3 = text::parse_qwen_tool_call_output(raw_trunc_fn, 64, *contract);
        require(out3.is_tool_call_response && out3.tool_calls.size() == 1,
                "recover truncated </function before </tool_call>");
    }

    // 5. Valid XML containing literal </parameter</function> inside code content stays exact via strict pass.
    {
        const std::string code = "const char* s = \"</parameter</function>\";\n// </function>\n// </tool_call>";
        const std::string raw =
            "<tool_call>\n<function=write>\n<parameter=content>\n" + code +
            "\n</parameter>\n</function>\n</tool_call>";
        auto out = text::parse_qwen_tool_call_output(raw, 64, *contract);
        require(out.is_tool_call_response && out.tool_calls.size() == 1,
                "strict pass preserves literal xml-like content");
        require(out.tool_calls[0].arguments_json.find("</parameter</function>") != std::string::npos,
                "literal </parameter</function> preserved verbatim");
    }

    // 6. Safety: mid-parameter truncation (e.g. max_tokens cut-off) must NOT be recovered.
    {
        const std::string truncated =
            "<tool_call>\n<function=bash>\n<parameter=command>\nrm -rf /tmp/partial";
        auto out = text::parse_qwen_tool_call_output(truncated, 64, *contract);
        require(!out.is_tool_call_response && out.tool_calls.empty(),
                "mid-parameter truncation must remain fallback");
        require(out.diagnostics.fallback_reason == ToolCallParseFallbackReason::MalformedStructure,
                "mid-parameter truncation fallback reason");
    }

    std::cout << "  tool-call XML recovery ok\n";
}

int main() {
    std::cout << "[test_text_and_spec]\n";
    test_reasoning_effort_and_cli();
    test_speculation_controller();
    test_tool_call_xml_recovery();
    test_qwen4_frontend_if_present();
    std::cout << "PASS\n";
    return 0;
}
