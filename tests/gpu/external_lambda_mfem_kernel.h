#include <proteus/JitInterface.h>

#include "raja_mfem_style_launch.h"

struct ExternalView {
  int *Data;
  PROTEUS_HOST_DEVICE int &operator()(int I, int J) const {
    return Data[I + 4 * J];
  }
};

template <int Bias>
void runMfem(const char *Filename, ExternalView V, int Weight) {
  MockMfemInterface::forall(
      4, 3,
      proteus::external_lambda(
          Filename,
          [V, Weight = proteus::jit_variable(Weight)] PROTEUS_HOST_DEVICE(
              int I, int J) { V(I, J) = Weight * (I + 4 * J) + Bias - 999; }));
}
