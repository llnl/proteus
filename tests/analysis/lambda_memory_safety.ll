target datalayout = "e-p:64:64"

@output = internal global i32 0

declare void @invoke(ptr) memory(read)

; A const wrapper may write through explicit arguments to another closure.
define internal void @writer(ptr %self, ptr %dst, ptr %src) !proteus.wrapper_call !0 !proteus.functor_size !1 {
  %value = load i32, ptr %src
  store i32 %value, ptr %dst
  ret void
}

; This still produces a MemoryDef, but its write cannot touch private %body.
define internal void @harmless(ptr %self, ptr %body, ptr %src) !proteus.wrapper_call !0 !proteus.functor_size !1 {
  %value = load i32, ptr %src
  store i32 %value, ptr @output
  ret void
}

define ptx_kernel void @writer_loop(ptr byval(i32) %body, ptr %source, ptr %other, i1 %condition) {
entry:
  br label %loop
loop:
  call void @invoke(ptr %body)
  call void @writer(ptr %other, ptr %body, ptr %source)
  br i1 %condition, label %loop, label %exit
exit:
  ret void
}

define ptx_kernel void @writer_conditional(ptr byval(i32) %body, ptr %source, ptr %other, i1 %condition) {
entry:
  br i1 %condition, label %overwrite, label %join
overwrite:
  call void @writer(ptr %other, ptr %body, ptr %source)
  br label %join
join:
  call void @invoke(ptr %body)
  ret void
}

define ptx_kernel void @writer_self_loop(ptr byval(i32) %body, ptr %source, ptr %other, i1 %condition) {
entry:
  br label %loop
loop:
  call void @invoke(ptr %body)
  call void @writer(ptr %body, ptr %body, ptr %source)
  br i1 %condition, label %loop, label %exit
exit:
  ret void
}

define ptx_kernel void @writer_self_conditional(ptr byval(i32) %body, ptr %source, ptr %other, i1 %condition) {
entry:
  br i1 %condition, label %overwrite, label %join
overwrite:
  call void @writer(ptr %body, ptr %body, ptr %source)
  br label %join
join:
  call void @invoke(ptr %body)
  ret void
}

define ptx_kernel void @harmless_loop(ptr byval(i32) %body, ptr %source, ptr %other, i1 %condition) {
entry:
  br label %loop
loop:
  call void @invoke(ptr %body)
  call void @harmless(ptr %other, ptr %body, ptr %source)
  br i1 %condition, label %loop, label %exit
exit:
  ret void
}

define ptx_kernel void @harmless_conditional(ptr byval(i32) %body, ptr %source, ptr %other, i1 %condition) {
entry:
  br i1 %condition, label %overwrite, label %join
overwrite:
  call void @harmless(ptr %other, ptr %body, ptr %source)
  br label %join
join:
  call void @invoke(ptr %body)
  ret void
}

!0 = !{i64 1}
!1 = !{i64 4}
