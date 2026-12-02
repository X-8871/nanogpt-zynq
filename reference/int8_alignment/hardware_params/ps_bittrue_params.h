#ifndef NANO_GPT_PS_BITTRUE_PARAMS_H
#define NANO_GPT_PS_BITTRUE_PARAMS_H

#define BITTRUE_LN_COEFF_BASE 0x13200000u
#define BITTRUE_LM_SCALE_BASE 0x13205000u
#define BITTRUE_LN_STAGE_BYTES (384u * 4u)
#define BITTRUE_LN_FINAL_STAGE 12u

static const uint32_t g_res1_input_mult_q30[6] = {0x0bf600d7u, 0x3d41806eu, 0x3d9e2243u, 0x3d2ef9a6u, 0x3de0cb7fu, 0x3de775b7u};
static const uint32_t g_res1_proj_mult_q30[6] = {0x3b4518aau, 0x04400405u, 0x0408b4ebu, 0x0393b397u, 0x03be2746u, 0x0398d1a7u};
static const uint32_t g_final_res1_mult_q30[6] = {0x0464e023u, 0x30f52db0u, 0x3a0479bdu, 0x3dab1482u, 0x3eaf3ea8u, 0x3ecb70f2u};
static const uint32_t g_final_ffn_mult_q30[6] = {0x3f72488du, 0x0f0ad250u, 0x0654dd07u, 0x0941069du, 0x1bd7fc69u, 0x15de2367u};

#endif
