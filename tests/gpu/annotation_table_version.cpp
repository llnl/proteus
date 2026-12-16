// The shell reports SIGABRT as 128 + 6.
// clang-format off
// RUN: ( %build/annotation_table_version.%ext; test $? -eq 134 ) 2>&1 | %FILECHECK %s
// clang-format on

#include <cstdint>

extern "C" void __proteus_register_kernel(void *Handle, void *Kernel,
                                          char *KernelName,
                                          const void *AnnotationTable);

int main() {
  alignas(8) const uint32_t Table[4] = {999, 64, 0, 0};
  char Name[] = "stale_kernel";
  __proteus_register_kernel(nullptr, nullptr, Name, Table);
  return 0;
}

// clang-format off
// CHECK: Annotation table of stale_kernel has version 999 and record size 64, expected version 1 and record size 64: the object was compiled with a different Proteus pass
// clang-format on
