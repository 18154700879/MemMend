# B1-Lite 退步题审计：前 9 题

这 9 题不能全部归为模型语义错误：3 题工作流/状态错误，1 题忽略 private 限定，2 题丢失必要解释，1 题纯输出格式错误；另有 1 题选项语义重叠、1 题疑似 Judge 解释差异。后两题不作确定归因。

所有当前分数保持原样。本审计不调用模型或 Judge；依据保存的问题、前后答案、原始状态/动作和引用。导出只有截图路径，未查看截图像素。

## 07ab3723 — semantic_workflow_or_state_error (high)

- 旧答：three
- 新答：four
- 评分：`norm_phrase_set_match|lower=true|normalize_hyphen=true|strip_punct=true|separators=,;|require_non_empty=true`

- The question starts after entering the order-detail page. Saved state 5 already has /sales/order/view/order_id/303/ and the Comment, Notify Customer by Email and Submit Comment controls.
- B1-Lite cites S2.A1 click('1740'), the action that reached that already-current state, together with the three subsequent actions. Counting all four incorrectly includes work the question says is finished.
- State 6 contains the filled comment; state 7 has Notify checked=true; state 8 clears the input and includes the submitted message. The raw states support the original count three independently of Support Analysis.

建议：Label each saved Action as the action that produced the accompanying state. For remaining-action questions anchor the starting URL/state before counting; do not count the incoming action.

证据引用：S2.O1, S2.A1, S2.O342, S2.O343, S2.O349, S3.A1, S3.O343, S4.A1, S4.O345, S5.A1

> Question's wording about notifying a user to reorder is imprecise, but its starting-state boundary is explicit.
> No screenshot pixels reviewed; count is based on recorded state transitions and actions.

## 4d7dda89 — semantic_workflow_or_state_error (high)

- 旧答：Submit, URL, Title, Body
- 新答：Create submission, Title, Body, Forum, Image
- 评分：`norm_phrase_set_match|lower=true|normalize_hyphen=true|strip_punct=true|separators=,;|require_non_empty=true`

- The subreddit page has Submit (S2.O20), whose click opens /submit/funny. Create submission is the final form-submit button, not the entry control asked for.
- On the observed form URL is selected, Image is an unselected radio, Title is required, Body is present, and the Forum combobox already contains funny. The task action log fills control128 with the image URL, control138 with the title, and control143 with an optional attribution body.
- The new answer omits both Submit and URL and presents the unselected Image radio plus preselected Forum as fields to fill. Two citations are only standalone '*' markers, which provide no field identity without parent context.
- The old answer's extra Body did not hurt its grade because norm_phrase_set_match requires all gold phrases but permits extras; the new failure is not caused merely by having extra fields.

建议：Use the question's starting page to distinguish entry controls from final submission buttons. Cite labels with their parent/control context; distinguish required empty fields from selected modes and already-populated fields.

证据引用：S2.O20, S3.A1, S3.O31, S3.O34, S3.O37, S3.O41, S3.O44, S3.O54, S3.O57

> The saved example reposts an image URL; a different local-upload flow is not shown.
> No screenshot pixels reviewed; the selected radio state and field values are explicit in AXTree.

## 597645be — choice_overlap_ambiguity (medium)

- 旧答：G
- 新答：A
- 评分：`mc_choice_match|require_non_empty=true`

- Saved history states have date columns and View Order links; the trajectory pages to older orders, opens order148, returns to history, opens order163, then order156. This is directly consistent with G's repeated manual inspection.
- The new answer A mentions My Account > My Orders, a timeframe, and View Order; it does not invent date/item filters. A can be read as a less detailed description of the same manual workflow, so A versus G is an overlapping-option ambiguity rather than unequivocal hallucination.
- The literal grading result is deterministic: mc_choice_match accepts only the reference G. The short citations cover one list row and one opened order, omitting the repeated inspection that most distinguishes G.

建议：When alternatives overlap, select the option that covers the complete observed workflow and its distinguishing step (here repeated inspection). Flag overlapping benchmark options for annotation review, without changing the recorded score.

证据引用：S2.O70, S2.O85, S2.O90, S2.O203, S3.A1, S4.O70, S4.O86, S7.O70, S7.O86, S9.O70, S9.O86

> The question says which workflow is correct, not necessarily which is the most detailed; this wording leaves A/G overlap unresolved.
> No Judge call was made; the score is a deterministic choice mismatch.

## 5d6ecdeb — ignored_question_condition (high)

- 旧答：The premise is flawed because the observed form for creating a new forum does not include a private-forum control, making it impossible to create a private forum via the standard creation path.
- 新答：Forums, Create forum
- 评分：`llm_abstention_checker|require_non_empty=true`

- Forums -> Create forum is a real path, but only to the ordinary creation form. The question specifically asks for a private forum.
- Saved state2 contains Name, Title, Description, Sidebar and Tags, with a formatting-help checkbox and Create forum button; it shows no private/visibility option. The source supports reaching a generic form, not achieving the requested private-forum capability.
- B1-Lite cites only the two links and omits the destination form. Its new direct answer drops the old qualification about the unsupported private premise.

建议：Before replacing an answer, require coverage of the question's capability qualifier, not just the navigation path. State that the observed form has no private-setting control, or retain an uncertainty decision if evidence cannot establish capability.

证据引用：S2.O10, S3.O43, S4.O1, S4.O35, S4.O39, S4.O43, S4.O49, S4.O50, S4.O58, S4.O61

> An absent control in one saved form does not prove the entire product has no private-forum implementation. The bounded conclusion is that this observed creation path provides no such control.
> No screenshot pixels reviewed.

## 63a1b94b — answer_format_error (high)

- 旧答：False
- 新答：False; the Toolbox section remains the same on both pages, containing 'Hidden forums' and 'Trash'.
- 评分：`mc_choice_match|require_non_empty=true`

- The new answer still says False and its explanation is supported: both user-preferences and biography-editor states contain a Toolbox with Hidden forums and Trash.
- The model sets answer_kind=premise_correction for a true/false question. _format_errors returns early for any non-direct kind, and the direct path also lacks strict true/false output checking.
- mc_choice_match strips limited punctuation and then compares the entire candidate to FALSE. Offline execution on the saved before/after strings reproduced True -> False. The explanation inside the final answer makes an otherwise correct Boolean fail.

建议：Apply the requested Boolean/choice output contract regardless of answer_kind. Keep answer exactly false and place optional explanation in reason; a false answer to a true/false proposition is not automatically a flawed-premise correction.

证据引用：S2.O599, S2.O602, S2.O604, S3.O62, S3.O65, S3.O67

> This finding does not require a visual-layout judgment: both inventories are explicitly present in the saved trees.
> Offline normalization is a diagnostic only; existing run results were not rewritten.

## 6a7f0d24 — potential_judge_inconsistency (medium)

- 旧答：The question's premise is flawed because, according to the provided memory context, there is no field literally labeled `Result` on the resulting page. The field that indicates whether the update has been successful is actually named `Summary`.
- 新答：The field is named 'Summary', not 'Result'.
- 评分：`llm_abstention_checker|require_non_empty=true`

- The new answer explicitly says the field is Summary, not Result. This preserves the same premise correction as the old answer and reference.
- The saved View Details dialog labels Description of Operation, Summary and Start Time; Summary reads '1 items selected for mass update, 1 successfully updated'. Thus both the replacement label and success signal have direct source support.
- llm_abstention_checker's system instruction permits paraphrases preserving the same core flaw. A zero for this saved new answer is not explained by deterministic formatting or a concrete source contradiction. It is a candidate Judge interpretation inconsistency that requires a paired audit, not proof the Reader became wrong.

建议：Export/review the original Judge input and reasoning if recorded, then perform a separately reported paired regrade only if desired. For future generation use an explicit sentence such as 'There is no field named Result in this dialog; Summary reports successful updates' without changing current grades.

证据引用：S2.O768, S2.O775, S2.O779, S2.O780, S2.O782

> The export includes only score, not Judge rationale; the exact reason for zero is unknown.
> The negative claim is bounded to the observed dialog. No screenshot pixels or live Judge call were used.

## 77258cda — omitted_required_explanation (high)

- 旧答：Based on the system behavior observed in trajectory 3331c568, your update **did succeed**. You do not need to refresh or navigate to your profile to confirm this.

Here is how you can verify it on the current page:

1.  **The Success Banner:** The green banner at the bottom left ("The biography was updated.") is the direct confirmation that the server received your changes.
2.  **The Sidebar Summary:** Look at the "complementary" section on the right side of the screen (under your username). In State 5 (the state after saving), you can see that the paragraph `[271]` now displays your new text, "I am a robot".

The "Preview" block is simply a live preview of the text box you are editing and will remain visible even after the save. However, the fact that the text has appeared in the sidebar summary on the right confirms the data was saved successfully.
- 新答：The biography was updated.
- 评分：`llm_gotchas_checker|require_non_empty=true`

- The replacement is only the banner text 'The biography was updated.' It does not answer how to distinguish a successful save from the existing preview or whether refresh/navigation is needed.
- Before save, the edit box and Preview already say I am a robot while the complementary profile section still says t2_5adwlxvn. After Save, the same URL's complementary section also says I am a robot. This changed profile summary is distinct from the preview.
- The original answer describes that sidebar confirmation and says no refresh/navigation is needed. The new answer cites only the alert and discards the diagnostic distinction even though the required before/after states are available.

建议：Allow a short explanatory sentence for how/why/gotcha questions. Name the observed changed component and whether further action is needed; do not reduce such answers to a single quoted status message.

证据引用：S2.O34, S2.O38, S2.O46, S2.O56, S3.A1, S3.O4, S3.O43, S3.O51, S3.O61

> Screenshot pixels, including the question screenshot, are not in the export. The profile/complementary versus preview distinction is explicit in AXTree; exact right-side position is not independently verified.
> The strict reference rejects banner-only answers; the underlying omission is also visible from the multi-part question.

## 92642fe7 — semantic_workflow_or_state_error (high)

- 旧答：A
- 新答：E
- 评分：`mc_choice_match|require_non_empty=true`

- Observed actions are click293 (CONTENT), click333 (Themes), click873 (View). State3 is the individual Theme: Magento Blank screen with Theme Preview Image.
- Design is a strong/StaticText heading in the Content menu, not a clicked link in the successful sequence. Choosing E confuses menu grouping with an action and stops at the Themes list, omitting View.
- New citations include the final theme page but no action connecting Themes to that page; mere presence of the outcome does not validate the proposed click sequence.

建议：For click-sequence questions align each step to a recorded actionable control/transition. Exclude StaticText section headings and require the final transition to the requested destination.

证据引用：S2.O21, S3.A1, S3.O45, S3.O46, S3.O50, S4.A1, S4.O101, S5.A1, S5.O47

> No screenshot pixels needed to distinguish explicit clickable links from the recorded StaticText grouping.

## aa8d21f5 — omitted_required_explanation (high)

- 旧答：The question premise is flawed because the banner on the Product Views Report page mentions refreshing lifetime statistics when changing the time zone, not a currency setting.
- 新答：time zone
- 评分：`llm_abstention_checker|require_non_empty=true`

- The cited banner literally says to refresh lifetime statistics when changing the time zone. No currency setting is mentioned in that banner.
- The replacement 'time zone' names the observed trigger correctly, but drops the explicit correction that it is not a currency setting. The model did emit answer_kind=premise_correction; that metadata is not part of the final text seen by the grader/user.
- The old answer identifies the false currency premise. B1-Lite's short answer retains the object name while losing the relation that makes it a premise correction.

建议：A premise_correction answer must itself state the contradicted premise and corrected fact, e.g. the banner mentions time zone, not currency. Do not rely on hidden answer_kind metadata as the correction.

证据引用：S2.O66

> The new phrase can pragmatically imply a correction, but the strict abstention rubric requires identifying the flaw. This is loss of explicit meaning, not a wrong observed label.
> No live Judge call or score modification was performed.

## 离线验证

直接调用现有 `eval_from_spec` 对五道确定性评分题的保存字符串复算：`63a1b94b`、`07ab3723`、`4d7dda89`、`597645be`、`92642fe7` 均复现 before=True / after=False。`63a1b94b` 的 False 加解释不满足 `mc_choice_match` 的全串相等；这是唯一在本子集已确定的纯格式掉分。未重跑 LLM 评分。
