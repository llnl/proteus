// The shell reports SIGABRT as 128 + 6.
// clang-format off
// RUN: ( %build/annotation_table_version; test $? -eq 134 ) 2>&1 | %FILECHECK %s
// clang-format on

#include <cstdint>

extern "C" void *__proteus_jit_entry(char *FnName, char *IR, int IRSize,
                                     void **Args, const void *AnnotationTable);

int main() {
  alignas(8) const uint32_t Table[4] = {999, 64, 0, 0};
  char Name[] = "stale_function";
  char IR[] = "";
  __proteus_jit_entry(Name, IR, 0, nullptr, Table);
  return 0;
}

// CHECK: Annotation table of stale_function has version 999 and record size 64,
// CHECK-SAME: expected version 1 and record size 64:
// CHECK-SAME: the object was compiled with a different Proteus pass
