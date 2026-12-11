import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { LANG_LABEL, TopicResult } from "../dto";
import CheckButton from "./CheckButton";

const FIELDS = [
  { key: "topic_id", label: `Topik ${LANG_LABEL.id}` },
  { key: "topic_en", label: `Topik ${LANG_LABEL.en}` },
] as const;

// the LLM's topics, editable before the yapping analysis runs
const GeneratedTopicEditor = ({
  topic,
  onChange,
  onAnalyze,
  disabled,
  analyzing,
}: {
  topic: TopicResult;
  onChange: (topic: TopicResult) => void;
  onAnalyze: () => void;
  disabled: boolean;
  analyzing: boolean;
}) => (
  <div className="flex flex-col gap-3 border-t pt-5">
    <p className="text-sm text-muted-foreground">
      Ini topik yang kami susun dari yapping-mu. Ubah kalau kurang pas.
    </p>
    <div className="grid gap-4 sm:grid-cols-2">
      {FIELDS.map(({ key, label }) => (
        <div key={key} className="flex flex-col gap-1.5">
          <Label htmlFor={key}>{label}</Label>
          <Textarea
            id={key}
            rows={3}
            value={topic[key]}
            onChange={(e) => onChange({ ...topic, [key]: e.target.value })}
          />
        </div>
      ))}
    </div>
    <div className="flex items-center justify-end gap-4">
      <span className="text-sm text-muted-foreground">Udah yappingnya?</span>
      <CheckButton
        loading={analyzing}
        onClick={onAnalyze}
        disabled={
          disabled || !topic.topic_id.trim() || !topic.topic_en.trim()
        }
      />
    </div>
  </div>
);

export default GeneratedTopicEditor;
