; @line: one capture per logical line, however it is wrapped.
[
  (assert_statement) (break_statement) (continue_statement) (delete_statement)
  (expression_statement) (future_import_statement) (global_statement)
  (import_from_statement) (import_statement) (nonlocal_statement) (pass_statement)
  (raise_statement) (return_statement) (type_alias_statement)
  (class_definition) (decorator) (for_statement) (function_definition) (if_statement)
  (match_statement) (try_statement) (while_statement) (with_statement)
  (case_clause) (elif_clause) (else_clause) (except_clause) (finally_clause)
] @line

(module . (comment)* . (expression_statement . (string) .) @docstring)
(function_definition body: (block . (comment)* . (expression_statement . (string) .) @docstring))
(class_definition body: (block . (comment)* . (expression_statement . (string) .) @docstring))

; Relative imports are the project's own code, so they are not captured.
(import_statement name: (dotted_name) @import)
(import_statement name: (aliased_import name: (dotted_name) @import))
(import_from_statement module_name: (dotted_name) @import)

(class_definition name: (identifier) @class)

(comment) @comment

(module (_) @block)
