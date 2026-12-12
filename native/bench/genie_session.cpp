// genie_session: cold-start, multi-turn and sustained scenarios on Qualcomm Genie.
//   genie_session <cold|multiturn|sustained> <config.json> <tokens.txt> [-s seconds]
// The config needs an unused eos-token, so every query generates its full token count. GenieDialog keeps its context between queries.
#include <GenieCommon.h>
#include <GenieDialog.h>

#include <sstream>

#include "session_common.h"

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: see source\n"); return 1; }
  double seconds = argc > 5 ? atof(argv[5]) : 600;
  const std::string mode = argv[1];
  const double t0 = rm10::now_s();
  std::stringstream cfg;
  cfg << std::ifstream(argv[2]).rdbuf();
  GenieDialogConfig_Handle_t ch = nullptr;
  GenieDialog_Handle_t dlg = nullptr;
  if (GenieDialogConfig_createFromJson(cfg.str().c_str(), &ch) != GENIE_STATUS_SUCCESS ||
      GenieDialog_create(ch, &dlg) != GENIE_STATUS_SUCCESS) { fprintf(stderr, "dialog create failed\n"); return 1; }
  struct Cb { const std::function<void()>* on; int n, max; } cb{};
  rm10::Engine e;
  e.reset = [&] { GenieDialog_reset(dlg); };
  e.generate = [&](const std::vector<int32_t>& in, int n, const std::function<void()>& on_token) {
    cb = {&on_token, 0, n};
    if (GenieDialog_setMaxNumTokens(dlg, n) != GENIE_STATUS_SUCCESS) { fprintf(stderr, "setMaxNumTokens failed\n"); return false; }
    Genie_Status_t st = GenieDialog_tokenQuery(
        dlg, (const uint32_t*)in.data(), (uint32_t)in.size(), GENIE_DIALOG_SENTENCE_COMPLETE,
        [](const uint32_t*, const uint32_t k, const GenieDialog_SentenceCode_t, const void* u) {
          Cb& c = *(Cb*)u;
          for (uint32_t i = 0; i < k && c.n < c.max; ++i) { ++c.n; (*c.on)(); }
        }, &cb);
    if (st != GENIE_STATUS_SUCCESS) fprintf(stderr, "tokenQuery status %d\n", (int)st);
    if (cb.n != n) fprintf(stderr, "got %d of %d tokens\n", cb.n, n);
    return st >= 0 && cb.n == n;
  };
  const auto toks = rm10::read_tokens(argv[3]);
  const int rc = rm10::run(mode, seconds, toks, e, rm10::now_s() - t0);
  fflush(stdout);
  GenieDialog_free(dlg);
  GenieDialogConfig_free(ch);
  return rc;
}
