type Patch=Record<string,unknown>;
type Store=Record<string,Record<string,Record<string,Patch>>>;
// A saved default is stored under the name its setting has on the form, so a default saved under an earlier name
// is one the form can neither show nor clear.
const RENAMED=[{scope:'video',from:'Generated audio',to:'Generate audio'}];
/** Defaults saved under an earlier name of their setting. `value` goes under the present name; it is null when
 * that name already has its own default, and then the earlier one is only removed. */
export function renamedDefaults(data:Store){
  const moves:{model:string;scope:string;from:string;to:string;value:Patch|null}[]=[];
  for(const [model,scopes] of Object.entries(data))for(const {scope,from,to} of RENAMED){
    const saved=scopes?.[scope]?.[from];
    if(saved)moves.push({model,scope,from,to,value:scopes[scope][to]?null:saved});
  }
  return moves;
}
